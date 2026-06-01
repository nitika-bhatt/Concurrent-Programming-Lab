# ============================================================
#  Roll No: 25201342
#  Easy (CO2) – DS1: Implement Vector Division using CUDA
#  Implementation: CUDA Python (Numba)
#  Dataset: DS1 – Vector Operations Dataset (10 Million floats)
# ============================================================

import numpy as np
import time
from numba import cuda

# ─────────────────────────────────────────────
#  CUDA Kernel: Element-wise vector division
#  C[i] = A[i] / B[i]   (safe: zero-division → 0.0)
# ─────────────────────────────────────────────
@cuda.jit
def vector_division_kernel(A, B, C, n):
    idx = cuda.grid(1)          # global thread index
    if idx < n:
        if B[idx] != 0.0:
            C[idx] = A[idx] / B[idx]
        else:
            C[idx] = 0.0        # handle divide-by-zero safely


def gpu_vector_division(A, B):
    """Allocate device memory, launch kernel, return result."""
    n = len(A)

    # Copy arrays to GPU
    d_A = cuda.to_device(A)
    d_B = cuda.to_device(B)
    d_C = cuda.device_array(n, dtype=np.float32)

    # Grid / block configuration
    threads_per_block = 256
    blocks_per_grid   = (n + threads_per_block - 1) // threads_per_block

    # Warm-up + timed launch
    vector_division_kernel[blocks_per_grid, threads_per_block](d_A, d_B, d_C, n)
    cuda.synchronize()          # flush warm-up

    t_start = time.perf_counter()
    vector_division_kernel[blocks_per_grid, threads_per_block](d_A, d_B, d_C, n)
    cuda.synchronize()
    t_end   = time.perf_counter()

    result = d_C.copy_to_host()
    return result, (t_end - t_start) * 1000   # ms


def cpu_vector_division(A, B):
    """NumPy baseline for comparison."""
    t_start = time.perf_counter()
    # np.where avoids ZeroDivisionError; mirrors kernel behaviour
    C = np.where(B != 0.0, A / B, 0.0)
    t_end   = time.perf_counter()
    return C, (t_end - t_start) * 1000


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    N = 10_000_000          # DS1 size

    print("=" * 55)
    print("  Vector Division using CUDA  (DS1 – 10M floats)")
    print("=" * 55)

    # Reproducible random data
    rng = np.random.default_rng(42)
    A   = rng.random(N).astype(np.float32) * 100.0
    # Keep denominator non-zero (values in [1, 101])
    B   = (rng.random(N).astype(np.float32) * 100.0) + 1.0

    # ── GPU ──────────────────────────────────
    gpu_result, gpu_time = gpu_vector_division(A, B)

    # ── CPU ──────────────────────────────────
    cpu_result, cpu_time = cpu_vector_division(A, B)

    # ── Verify correctness ───────────────────
    max_err = np.max(np.abs(gpu_result - cpu_result))

    # ── Report ───────────────────────────────
    print(f"\nVector size          : {N:,}")
    print(f"\nFirst 5 elements of A: {A[:5]}")
    print(f"First 5 elements of B: {B[:5]}")
    print(f"First 5 of C (GPU)   : {gpu_result[:5]}")
    print(f"First 5 of C (CPU)   : {cpu_result[:5]}")
    print(f"\nMax absolute error   : {max_err:.6e}")
    print(f"\nCPU time             : {cpu_time:.4f} ms")
    print(f"GPU time             : {gpu_time:.4f} ms")
    print(f"Speedup (CPU/GPU)    : {cpu_time / gpu_time:.2f}x")
    print("=" * 55)
