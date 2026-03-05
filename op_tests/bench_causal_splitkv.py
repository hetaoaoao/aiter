#!/usr/bin/env python
"""
Benchmark for split-KV attention with causal masking.
Tests Q=4 (draft tokens) with different KV lengths (1k, 4k, 10k).
"""

import sys
import os
import math
import time

sys.path.insert(0, '/mnt/share2/hetao/aiter')

import torch
import aiter
from aiter import dtypes

def benchmark_attention(
    context_len: int,
    mtp: int = 4,
    num_seqs: int = 1,
    num_heads: int = 12,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    num_iters: int = 10,
    warmup_iters: int = 3,
):
    """Benchmark paged_attention_ragged with causal masking."""
    
    device = "cuda:0"
    dtype = dtypes.bf16
    scale = 1.0 / math.sqrt(head_dim)
    block_size = 1
    
    # Create tensors
    query = torch.randn(num_seqs * mtp, num_heads, head_dim, dtype=dtype, device=device)
    total_kv_tokens = num_seqs * context_len
    key_cache = torch.randn(total_kv_tokens, 1, num_kv_heads, head_dim, dtype=dtype, device=device)
    value_cache = torch.randn(total_kv_tokens, 1, num_kv_heads, head_dim, dtype=dtype, device=device)
    
    kv_indptr = torch.arange(0, (num_seqs + 1) * context_len, context_len, dtype=torch.int32, device=device)
    kv_page_indices = torch.arange(total_kv_tokens, dtype=torch.int32, device=device)
    kv_last_page_len = torch.ones(num_seqs, dtype=torch.int32, device=device)
    
    partition_size = 256
    max_num_partitions = (context_len + partition_size - 1) // partition_size
    
    # Workspace buffer
    workspace_size = num_seqs * num_heads * max_num_partitions * 2 * 4  # exp_sums + max_logits
    workspace_size += num_seqs * num_heads * max_num_partitions * head_dim * 2  # tmp_out
    workspace_buffer = torch.empty(max(workspace_size, 1024 * 1024), dtype=torch.uint8, device=device)
    
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    output = torch.empty_like(query)
    
    # Warmup
    for _ in range(warmup_iters):
        aiter.paged_attention_ragged(
            output,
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
            True,  # is_causal
        )
    
    torch.cuda.synchronize()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(num_iters):
        aiter.paged_attention_ragged(
            output,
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
            True,  # is_causal
        )
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time_ms = (end - start) * 1000 / num_iters
    
    # Calculate throughput (tokens per second)
    # Each forward pass processes mtp query tokens
    throughput = mtp * 1000 / avg_time_ms
    
    return avg_time_ms, throughput, output


def main():
    print("=" * 70)
    print("Split-KV Attention Performance Benchmark (Q=4, Causal Masking)")
    print("=" * 70)
    
    mtp = 4  # Draft tokens
    context_lengths = [1024, 4096, 10240]
    
    print(f"\nConfiguration:")
    print(f"  Q (mtp): {mtp}")
    print(f"  num_seqs: 1")
    print(f"  num_heads: 12, num_kv_heads: 1, head_dim: 128")
    print(f"  GQA ratio: 12")
    print()
    
    results = []
    
    for ctx_len in context_lengths:
        print(f"Testing KV length = {ctx_len}...", flush=True)
        try:
            time_ms, throughput, output = benchmark_attention(
                context_len=ctx_len,
                mtp=mtp,
                num_seqs=1,
                num_heads=12,
                num_kv_heads=1,
                head_dim=128,
            )
            
            # Check output is not NaN
            has_nan = torch.isnan(output).any().item()
            
            result = {
                'kv_len': ctx_len,
                'time_ms': time_ms,
                'throughput': throughput,
                'has_nan': has_nan,
                'status': 'PASS' if not has_nan else 'FAIL (NaN)'
            }
            results.append(result)
            
            print(f"  Time: {time_ms:.3f} ms")
            print(f"  Throughput: {throughput:.1f} tok/s")
            print(f"  Output valid: {not has_nan}")
            print()
            
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'kv_len': ctx_len,
                'time_ms': float('inf'),
                'throughput': 0,
                'has_nan': True,
                'status': f'ERROR: {e}'
            })
            print()
    
    # Summary
    print("=" * 70)
    print("Summary:")
    print("-" * 70)
    print(f"{'KV Length':<12} {'Time (ms)':<12} {'Throughput':<15} {'Status':<15}")
    print("-" * 70)
    
    for r in results:
        print(f"{r['kv_len']:<12} {r['time_ms']:<12.3f} {r['throughput']:<15.1f} {r['status']:<15}")
    
    print("=" * 70)
    
    # Performance ratio check
    if len(results) >= 2 and results[0]['status'] == 'PASS' and results[1]['status'] == 'PASS':
        ratio = results[1]['time_ms'] / results[0]['time_ms']
        print(f"\nPerformance ratio (4k/1k): {ratio:.2f}x")
        print(f"Expected for linear scan: ~4x")
        print(f"Expected for split-KV: ~1-2x")
    
    if len(results) >= 3 and results[0]['status'] == 'PASS' and results[2]['status'] == 'PASS':
        ratio = results[2]['time_ms'] / results[0]['time_ms']
        print(f"\nPerformance ratio (10k/1k): {ratio:.2f}x")
        print(f"Expected for linear scan: ~10x")
        print(f"Expected for split-KV: ~1-3x")
    
    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
