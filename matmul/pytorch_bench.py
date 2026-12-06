import time
import torch

import math
import time
import torch


def run_batch(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, iters: int, is_cuda: bool) -> float:
    """Runs `iters` multiplications and returns total elapsed time in seconds."""
    if is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(iters):
        torch.matmul(a, b, out=out)

    if is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - start


def benchmark_matmul(
    size: int,
    warmup_secs: float = 3.0,
    measure_secs: float = 5.0,
    num_samples: int = 100,
):
    device = torch.device("cpu")
    is_cuda = device.type == "cuda"
    print(f"Benchmarking {size}x{size} float32 matmul on: {device}")

    a = torch.randn(size, size, dtype=torch.float32, device=device)
    b = torch.randn(size, size, dtype=torch.float32, device=device)
    out = torch.empty(size, size, dtype=torch.float32, device=device)

    # 1. Warmup phase (~3s) + estimate single-iteration latency
    print(f"Warming up for {warmup_secs:.1f}s...")
    warmup_start = time.perf_counter()
    warmup_iters = 0
    batch_size = 10

    while (time.perf_counter() - warmup_start) < warmup_secs:
        elapsed = run_batch(a, b, out, batch_size, is_cuda)
        warmup_iters += batch_size
        # Adjust batch size during warmup so each check takes ~10ms
        if elapsed < 0.005:
            batch_size *= 2

    est_sec_per_iter = (time.perf_counter() - warmup_start) / warmup_iters

    # 2. Calibrate sample size so `num_samples` batches take ~`measure_secs`
    target_sample_time = measure_secs / num_samples
    iters_per_sample = max(1, int(target_sample_time / est_sec_per_iter))
    total_iters = iters_per_sample * num_samples

    print(
        f"Collecting {num_samples} samples ({iters_per_sample:,} iters/sample, "
        f"{total_iters:,} total iters) over ~{measure_secs:.1f}s..."
    )

    # 3. Measurement phase (~5s)
    sample_times_per_iter = []
    measure_start = time.perf_counter()

    for _ in range(num_samples):
        batch_elapsed = run_batch(a, b, out, iters_per_sample, is_cuda)
        sample_times_per_iter.append(batch_elapsed / iters_per_sample)

    total_measure_time = time.perf_counter() - measure_start

    # 4. Calculate statistics (mean & sample standard deviation)
    mean_sec = sum(sample_times_per_iter) / num_samples
    variance = sum((t - mean_sec) ** 2 for t in sample_times_per_iter) / (num_samples - 1)
    stddev_sec = math.sqrt(variance)

    mean_us = mean_sec * 1e6
    stddev_us = stddev_sec * 1e6
    iters_per_sec = 1.0 / mean_sec

    print("\n--- Results ---")
    print(f"Measurement time: {total_measure_time:.2f} s")
    print(f"Time per matmul:  {mean_us:.2f} µs ± {stddev_us:.2f} µs (mean ± stddev)")
    print(f"Throughput:       {iters_per_sec:,.0f} iterations/sec")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    with torch.no_grad():
        benchmark_matmul(16)
        benchmark_matmul(64)
        benchmark_matmul(256)
        benchmark_matmul(512)
        benchmark_matmul(1024)
