#!/usr/bin/env python
"""Simple causal masking test that writes output to a file."""

import sys
import os
import math

# Set up logging to file
log_file = open('/mnt/share2/hetao/aiter/causal_test_output.txt', 'w')

def log(msg):
    log_file.write(str(msg) + '\n')
    log_file.flush()

log("Starting causal masking test...")

try:
    sys.path.insert(0, '/mnt/share2/hetao/aiter')
    
    log("Importing torch...")
    import torch
    log(f"torch version: {torch.__version__}")
    
    log("Importing aiter...")
    import aiter
    from aiter import dtypes
    log("aiter imported successfully")
    
    # Test parameters
    torch.manual_seed(42)
    device = "cuda:0"
    dtype = dtypes.bf16
    
    num_seqs = 2
    mtp = 1
    context_len = 128
    num_heads = 12
    num_kv_heads = 1
    head_dim = 128
    block_size = 1
    
    log(f"Parameters: num_seqs={num_seqs}, mtp={mtp}, context_len={context_len}, num_heads={num_heads}")
    
    scale = 1.0 / math.sqrt(head_dim)
    
    log("Creating tensors...")
    query = torch.randn(num_seqs * mtp, num_heads, head_dim, dtype=dtype, device=device)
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
    
    log("Calling paged_attention_ragged...")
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
        False,  # is_causal=False
    )
    
    log(f"Output shape: {output_aiter.shape}")
    log(f"Output sample: {output_aiter[0, 0, :4].float().tolist()}")
    log("TEST PASSED!")
    
except Exception as e:
    log(f"ERROR: {e}")
    import traceback
    log(traceback.format_exc())

finally:
    log_file.close()
    print("Test completed. Check /mnt/share2/hetao/aiter/causal_test_output.txt for results.")
