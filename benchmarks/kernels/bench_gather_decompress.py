# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Benchmark: pre-allocated vs per-call tensor allocation for the
_gather_and_decompress_all hot path in sparse MLA attention.

Measures the cost of:
  1. torch.empty (workspace) — per-call allocation vs slicing a pre-allocated buffer
  2. torch.repeat_interleave (token_to_seq) — per-call allocation vs copy into buffer

DeepSeek-V3 dimensions:
  kv_lora_rank = 512, qk_rope_head_dim = 64 → cache head_size = 576

Usage:
  python benchmarks/kernels/bench_gather_decompress.py
"""

import argparse
import time
from collections.abc import Callable

import torch


# DeepSeek-V3 MLA cache dimensions
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
HEAD_SIZE = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576


def _make_seq_lens(
    total_tokens: int, num_reqs: int, device: torch.device
) -> torch.Tensor:
    """Create roughly uniform sequence lengths summing to total_tokens."""
    base = total_tokens // num_reqs
    remainder = total_tokens % num_reqs
    lens = [base + (1 if i < remainder else 0) for i in range(num_reqs)]
    return torch.tensor(lens, dtype=torch.int32, device=device)


# ── Baseline: per-call allocation (mirrors original code) ────────────────────


def baseline_alloc(
    total_tokens: int,
    head_size: int,
    num_reqs: int,
    seq_lens_t: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    workspace = torch.empty(total_tokens, head_size, dtype=dtype, device=device)
    token_to_seq = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=device),
        seq_lens_t,
    )
    return workspace, token_to_seq


# ── Optimized: slice from pre-allocated buffers ──────────────────────────────


def prealloc_slice(
    total_tokens: int,
    head_size: int,
    num_reqs: int,
    seq_lens_t: torch.Tensor,
    ws_buffer: torch.Tensor,
    tts_buffer: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    workspace = ws_buffer[:total_tokens, :head_size]
    token_to_seq = tts_buffer[:total_tokens]
    seq_indices = torch.arange(num_reqs, dtype=torch.int32, device=device)
    token_to_seq.copy_(torch.repeat_interleave(seq_indices, seq_lens_t))
    return workspace, token_to_seq


# ── Benchmark harness ────────────────────────────────────────────────────────


def bench(
    fn: Callable,
    num_warmup: int = 10,
    num_iters: int = 100,
) -> float:
    """Run fn for warmup+iters and return mean latency in ms."""
    for _ in range(num_warmup):
        fn()
    torch.accelerator.synchronize()

    start = time.perf_counter()
    for _ in range(num_iters):
        fn()
    torch.accelerator.synchronize()
    elapsed = time.perf_counter() - start

    return elapsed / num_iters * 1000  # ms


@torch.inference_mode()
def run_benchmark(
    dtype: torch.dtype,
    dtype_name: str,
    max_buffer_tokens: int,
    num_warmup: int,
    num_iters: int,
):
    device = torch.device("cuda")

    token_counts = [256, 1024, 4096, 8192, 16384, 32768]
    req_counts = [1, 4, 16, 64]

    # Pre-allocate buffers (done once, like __init__)
    ws_buffer = torch.empty(
        max_buffer_tokens, HEAD_SIZE, dtype=dtype, device=device
    )
    tts_buffer = torch.empty(max_buffer_tokens, dtype=torch.int32, device=device)

    print("=" * 90)
    print(
        "Benchmark: pre-allocated buffer slice vs per-call torch.empty "
        "for _gather_and_decompress_all"
    )
    print("=" * 90)
    print(f"Cache head_size: {HEAD_SIZE}  (kv_lora_rank={KV_LORA_RANK}, "
          f"qk_rope_head_dim={QK_ROPE_HEAD_DIM})")
    print(f"dtype: {dtype_name}")
    print(f"Pre-allocated buffer: {max_buffer_tokens} tokens")
    print(f"Warmup: {num_warmup}, Iterations: {num_iters}")
    print()
    print(
        f"{'tokens':>8} | {'reqs':>5} | {'baseline (ms)':>14} | "
        f"{'prealloc (ms)':>14} | {'speedup':>8} | {'saved (ms)':>10}"
    )
    print("-" * 75)

    all_speedups: list[float] = []

    for total_tokens in token_counts:
        if total_tokens > max_buffer_tokens:
            continue
        for num_reqs in req_counts:
            if num_reqs > total_tokens:
                continue

            seq_lens_t = _make_seq_lens(total_tokens, num_reqs, device)

            base_ms = bench(
                lambda: baseline_alloc(
                    total_tokens, HEAD_SIZE, num_reqs, seq_lens_t, dtype, device
                ),
                num_warmup=num_warmup,
                num_iters=num_iters,
            )

            pre_ms = bench(
                lambda: prealloc_slice(
                    total_tokens,
                    HEAD_SIZE,
                    num_reqs,
                    seq_lens_t,
                    ws_buffer,
                    tts_buffer,
                    device,
                ),
                num_warmup=num_warmup,
                num_iters=num_iters,
            )

            speedup = base_ms / pre_ms if pre_ms > 0 else float("inf")
            saved = base_ms - pre_ms
            all_speedups.append(speedup)

            print(
                f"{total_tokens:>8} | {num_reqs:>5} | {base_ms:>14.4f} | "
                f"{pre_ms:>14.4f} | {speedup:>7.2f}x | {saved:>+10.4f}"
            )

    print("=" * 90)

    if all_speedups:
        print("\nSpeedup summary:")
        print(f"  Min:  {min(all_speedups):.2f}x")
        print(f"  Max:  {max(all_speedups):.2f}x")
        print(f"  Mean: {sum(all_speedups) / len(all_speedups):.2f}x")

        large = [s for s, t in zip(all_speedups, token_counts) if t >= 4096]
        if large:
            print(
                f"  Mean (tokens >= 4096): "
                f"{sum(large) / len(large):.2f}x"
            )

    print()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Benchmark pre-allocated vs per-call allocation for "
        "sparse MLA _gather_and_decompress_all"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="Max tokens for pre-allocated buffer (default: 32768)",
    )
    parser.add_argument(
        "--warmup", type=int, default=10, help="Warmup iterations (default: 10)"
    )
    parser.add_argument(
        "--iters", type=int, default=100, help="Benchmark iterations (default: 100)"
    )
    args = parser.parse_args()

    run_benchmark(
        torch.bfloat16,
        "bfloat16",
        args.max_tokens,
        args.warmup,
        args.iters,
    )


if __name__ == "__main__":
    main()
