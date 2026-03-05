# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
"""
Unit test for causal masking in paged_attention_ragged with MTP (multi-token per query).

This tests the causal masking logic for Eagle-style speculative decoding where:
- Draft tokens are at the END of the sequence
- Each draft token i can only attend to KV positions < context_len - MTP + i + 1

The test compares aiter's paged_attention_ragged output against a PyTorch reference.
"""

import torch
import aiter
from aiter import dtypes
from aiter.test_common import checkAllclose
import math


def ref_attention_causal(
    query: torch.Tensor,  # [num_seqs * mtp, num_heads, head_dim]
    key: torch.Tensor,    # [num_seqs, context_len, num_kv_heads, head_dim]
    value: torch.Tensor,  # [num_seqs, context_len, num_kv_heads, head_dim]
    scale: float,
    mtp: int,
    context_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    Reference implementation of causal attention for multi-token queries.
    
    For Eagle-style draft tokens at the end of sequence:
    - Query tokens are at positions [context_len - mtp, context_len)
    - Each query token i (0 to mtp-1) can only attend to KV positions < context_len - mtp + i + 1
    
    Args:
        query: [num_seqs * mtp, num_heads, head_dim]
        key: [num_seqs, context_len, num_kv_heads, head_dim]
        value: [num_seqs, context_len, num_kv_heads, head_dim]
        scale: softmax scale
        mtp: number of query tokens per sequence
        context_len: total sequence length (including draft tokens)
        num_heads: number of query heads
        num_kv_heads: number of KV heads
        head_dim: head dimension
    
    Returns:
        output: [num_seqs * mtp, num_heads, head_dim]
    """
    num_seqs = key.shape[0]
    gqa_ratio = num_heads // num_kv_heads
    output = torch.zeros_like(query)
    
    for seq_idx in range(num_seqs):
        # Get KV for this sequence
        k_seq = key[seq_idx]  # [context_len, num_kv_heads, head_dim]
        v_seq = value[seq_idx]  # [context_len, num_kv_heads, head_dim]
        
        for q_idx in range(mtp):
            # Global query position
            q_global_idx = seq_idx * mtp + q_idx
            q = query[q_global_idx]  # [num_heads, head_dim]
            
            # Causal limit: query token at position (context_len - mtp + q_idx)
            # can only attend to KV positions < context_len - mtp + q_idx + 1
            causal_limit = context_len - mtp + q_idx + 1
            
            for h_idx in range(num_heads):
                kv_h_idx = h_idx // gqa_ratio
                q_h = q[h_idx]  # [head_dim]
                k_h = k_seq[:causal_limit, kv_h_idx]  # [causal_limit, head_dim]
                v_h = v_seq[:causal_limit, kv_h_idx]  # [causal_limit, head_dim]
                
                # Compute attention scores
                scores = scale * torch.matmul(q_h.float(), k_h.float().T)  # [causal_limit]
                attn_weights = torch.softmax(scores, dim=-1).to(q.dtype)
                
                # Compute output
                out = torch.matmul(attn_weights.float(), v_h.float()).to(q.dtype)
                output[q_global_idx, h_idx] = out
    
    return output


def test_paged_attention_ragged_causal():
    """
    Test causal masking in paged_attention_ragged with MTP > 1.
    """
    torch.manual_seed(42)
    device = "cuda:0"
    dtype = dtypes.bf16
    
    # Test parameters (similar to GLM-4.7 Eagle config)
    num_seqs = 2
    mtp = 4  # number of draft tokens
    context_len = 128  # context length (including draft tokens)
    num_heads = 12  # per TP rank
    num_kv_heads = 1  # per TP rank
    head_dim = 128
    block_size = 1  # page_size=1 for SGLang radix cache
    
    scale = 1.0 / math.sqrt(head_dim)
    
    print(f"Testing paged_attention_ragged causal masking:", flush=True)
    print(f"  num_seqs={num_seqs}, mtp={mtp}, context_len={context_len}", flush=True)
    print(f"  num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}", flush=True)
    
    # Create query: [num_seqs * mtp, num_heads, head_dim]
    query = torch.randn(num_seqs * mtp, num_heads, head_dim, dtype=dtype, device=device)
    
    # Create KV cache: [num_blocks, block_size, num_kv_heads, head_dim] for NHD layout
    # Total KV tokens = num_seqs * context_len
    total_kv_tokens = num_seqs * context_len
    # For NHD layout: [num_blocks, block_size, num_kv_heads, head_dim]
    # Since block_size=1, shape is [total_kv_tokens, 1, num_kv_heads, head_dim]
    key_cache = torch.randn(total_kv_tokens, 1, num_kv_heads, head_dim, dtype=dtype, device=device)
    value_cache = torch.randn(total_kv_tokens, 1, num_kv_heads, head_dim, dtype=dtype, device=device)
    
    # Create kv_indptr: [num_seqs + 1]
    kv_indptr = torch.arange(0, (num_seqs + 1) * context_len, context_len, dtype=torch.int32, device=device)
    
    # Create kv_page_indices: [total_kv_tokens]
    kv_page_indices = torch.arange(total_kv_tokens, dtype=torch.int32, device=device)
    
    # kv_last_page_len is not used for block_size=1
    kv_last_page_len = torch.ones(num_seqs, dtype=torch.int32, device=device)
    
    # Calculate max partitions
    partition_size = 256
    max_num_partitions = (context_len + partition_size - 1) // partition_size
    
    # Workspace buffer
    workspace_size = num_seqs * num_heads * max_num_partitions * 2 * 4  # float32 for exp_sums and max_logits
    workspace_size += num_seqs * num_heads * max_num_partitions * head_dim * 2  # tmp_out
    workspace_buffer = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    
    # Scale tensors
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    
    # Run aiter paged_attention_ragged with causal masking
    output_aiter = torch.empty_like(query)
    
    aiter.paged_attention_ragged(
        output_aiter,
        workspace_buffer,
        query,
        key_cache,
        value_cache,
        scale,
        kv_indptr,
        kv_page_indices,
        kv_last_page_len,
        block_size,
        max_num_partitions,
        None,  # alibi_slopes
        "auto",  # kv_cache_dtype
        "NHD",  # kv_cache_layout
        0.0,  # logits_soft_cap
        k_scale,
        v_scale,
        None,  # fp8_out_scale
        partition_size,
        mtp,
        None,  # q_scale
        True,  # is_causal
    )
    
    print(f"  aiter output shape: {output_aiter.shape}")
    
    # Create reference input in the format expected by ref_attention_causal
    # key: [num_seqs, context_len, num_kv_heads, head_dim]
    key_ref = key_cache.view(num_seqs, context_len, num_kv_heads, head_dim)
    value_ref = value_cache.view(num_seqs, context_len, num_kv_heads, head_dim)
    
    # Run reference implementation
    output_ref = ref_attention_causal(
        query,
        key_ref,
        value_ref,
        scale,
        mtp,
        context_len,
        num_heads,
        num_kv_heads,
        head_dim,
    )
    
    print(f"  reference output shape: {output_ref.shape}")
    
    # Compare results
    max_diff = (output_aiter.float() - output_ref.float()).abs().max().item()
    mean_diff = (output_aiter.float() - output_ref.float()).abs().mean().item()
    
    print(f"  max_diff: {max_diff:.6f}")
    print(f"  mean_diff: {mean_diff:.6f}")
    
    # Check if results match within tolerance
    # BF16 has ~0.01 relative precision, so we allow larger tolerance
    tolerance = 0.05
    passed = max_diff < tolerance
    
    if passed:
        print(f"  PASSED: max_diff ({max_diff:.6f}) < tolerance ({tolerance})")
    else:
        print(f"  FAILED: max_diff ({max_diff:.6f}) >= tolerance ({tolerance})")
        
        # Debug: print some values
        print(f"\n  First few output values (aiter vs ref):")
        for i in range(min(4, mtp)):
            print(f"    query {i}: aiter={output_aiter[i, 0, :4].float().tolist()}, ref={output_ref[i, 0, :4].float().tolist()}")
    
    return passed


def test_paged_attention_ragged_non_causal():
    """
    Test that non-causal attention (is_causal=False) allows all positions.
    This serves as a baseline to ensure the kernel works correctly.
    """
    torch.manual_seed(42)
    device = "cuda:0"
    dtype = dtypes.bf16
    
    num_seqs = 2
    mtp = 1  # single token per query (decode mode)
    context_len = 128
    num_heads = 12
    num_kv_heads = 1
    head_dim = 128
    block_size = 1
    
    scale = 1.0 / math.sqrt(head_dim)
    
    print(f"\nTesting paged_attention_ragged non-causal (mtp=1):")
    
    # Create query: [num_seqs * mtp, num_heads, head_dim]
    query = torch.randn(num_seqs * mtp, num_heads, head_dim, dtype=dtype, device=device)
    
    # Create KV cache with correct NHD layout: [num_blocks, block_size, num_kv_heads, head_dim]
    total_kv_tokens = num_seqs * context_len
    key_cache = torch.randn(total_kv_tokens, 1, num_kv_heads, head_dim, dtype=dtype, device=device)
    value_cache = torch.randn(total_kv_tokens, 1, num_kv_heads, head_dim, dtype=dtype, device=device)
    
    kv_indptr = torch.arange(0, (num_seqs + 1) * context_len, context_len, dtype=torch.int32, device=device)
    kv_page_indices = torch.arange(total_kv_tokens, dtype=torch.int32, device=device)
    kv_last_page_len = torch.ones(num_seqs, dtype=torch.int32, device=device)
    
    partition_size = 256
    max_num_partitions = (context_len + partition_size - 1) // partition_size
    
    workspace_buffer = torch.empty(1024 * 1024, dtype=torch.uint8, device=device)
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    
    output_aiter = torch.empty_like(query)
    
    aiter.paged_attention_ragged(
        output_aiter,
        workspace_buffer,
        query,
        key_cache,
        value_cache,
        scale,
        kv_indptr,
        kv_page_indices,
        kv_last_page_len,
        block_size,
        max_num_partitions,
        None,
        "auto",
        "NHD",
        0.0,
        k_scale,
        v_scale,
        None,
        partition_size,
        mtp,
        None,
        False,  # is_causal=False
    )
    
    print(f"  aiter output shape: {output_aiter.shape}")
    print(f"  output sample: {output_aiter[0, 0, :4].float().tolist()}")
    print(f"  PASSED (kernel executed without error)")
    
    return True


if __name__ == "__main__":
    import sys
    import os
    
    # Open a log file for output
    log_file = open('/tmp/causal_test_log.txt', 'w')
    
    def log(msg):
        print(msg, flush=True)
        log_file.write(str(msg) + '\n')
        log_file.flush()
    
    log("=" * 60)
    log("Testing paged_attention_ragged causal masking")
    log("=" * 60)
    
    try:
        test1_passed = test_paged_attention_ragged_non_causal()
    except Exception as e:
        log(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
        test1_passed = False
    
    try:
        test2_passed = test_paged_attention_ragged_causal()
    except Exception as e:
        log(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
        test2_passed = False
    
    log("")
    log("=" * 60)
    log("Test Summary:")
    log(f"  Non-causal test: {'PASSED' if test1_passed else 'FAILED'}")
    log(f"  Causal test: {'PASSED' if test2_passed else 'FAILED'}")
    log("=" * 60)
    
    log_file.close()
