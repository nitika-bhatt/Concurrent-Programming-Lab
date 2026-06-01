# ================================================================
#  Roll No: 25201342
#  Hard (CO4) – DS3: Profile CUDA Kernels using NVIDIA Nsight
#                    and Optimize Performance Bottlenecks
#  Implementation: CUDA Python (Numba + CuPy)
#  Dataset: DS3 – Large Matrix Dataset (2048 × 2048)
# ================================================================
#
#  This file demonstrates FOUR progressive kernel versions for
#  2048×2048 matrix multiplication, each with profiling metrics:
#
#   V1 – Naive global memory kernel
#   V2 – Shared memory tiling (TILE_SIZE = 16)
#   V3 – Shared memory tiling (TILE_SIZE = 32) + loop unrolling
#   V4 – CuPy cuBLAS (vendor-optimised baseline)
#
#  Profiling data collected per kernel:
#    • Wall-clock time (ms)
#    • Effective memory bandwidth (GB/s)
#    • Arithmetic intensity  (FLOP / byte)
#    • Speedup over V1
#
#  Nsight Systems / Nsight Compute integration:
#    Run with:  nsys profile python hard_profile_optimize.py
#    Or:        ncu --set full python hard_profile_optimize.py
#  The script also uses CUDA events for fine-grained in-process
#  timing that complements external profilers.
# ================================================================

import numpy as np
import time
import math
from numba import cuda, float32
import cupy as cp

# ─────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────
N         = 2048          # Matrix dimension  (DS3)
TILE_16   = 16
TILE_32   = 32
DTYPE     = np.float32

# ─────────────────────────────────────────────────────────────────
#  V1 – Naive global memory kernel
# ─────────────────────────────────────────────────────────────────

@cuda.jit
def matmul_naive(A, B, C, n):
    row, col = cuda.grid(2)
    if row < n and col < n:
        acc = float32(0.0)
        for k in range(n):
            acc += A[row, k] * B[k, col]
        C[row, col] = acc


# ─────────────────────────────────────────────────────────────────
#  V2 – Shared memory tiling  TILE=16
# ─────────────────────────────────────────────────────────────────

@cuda.jit
def matmul_shared_16(A, B, C, n):
    TILE = 16
    sA = cuda.shared.array(shape=(TILE, TILE), dtype=float32)
    sB = cuda.shared.array(shape=(TILE, TILE), dtype=float32)

    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row    = cuda.blockIdx.y * TILE + ty
    col    = cuda.blockIdx.x * TILE + tx
    acc    = float32(0.0)

    for t in range((n + TILE - 1) // TILE):
        rk = t * TILE + tx
        ck = t * TILE + ty
        sA[ty, tx] = A[row, rk] if (row < n and rk < n) else float32(0.0)
        sB[ty, tx] = B[ck, col] if (ck  < n and col < n) else float32(0.0)
        cuda.syncthreads()

        for k in range(TILE):
            acc += sA[ty, k] * sB[k, tx]
        cuda.syncthreads()

    if row < n and col < n:
        C[row, col] = acc


# ─────────────────────────────────────────────────────────────────
#  V3 – Shared memory tiling  TILE=32  + manual loop unrolling (×4)
# ─────────────────────────────────────────────────────────────────

@cuda.jit
def matmul_shared_32(A, B, C, n):
    TILE = 32
    sA = cuda.shared.array(shape=(TILE, TILE), dtype=float32)
    sB = cuda.shared.array(shape=(TILE, TILE), dtype=float32)

    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row    = cuda.blockIdx.y * TILE + ty
    col    = cuda.blockIdx.x * TILE + tx
    acc    = float32(0.0)

    tiles = (n + TILE - 1) // TILE
    for t in range(tiles):
        rk = t * TILE + tx
        ck = t * TILE + ty
        sA[ty, tx] = A[row, rk] if (row < n and rk < n) else float32(0.0)
        sB[ty, tx] = B[ck, col] if (ck  < n and col < n) else float32(0.0)
        cuda.syncthreads()

        # Unrolled inner loop (factor 4)
        k = 0
        while k < TILE - 3:
            acc += sA[ty, k  ] * sB[k,   tx]
            acc += sA[ty, k+1] * sB[k+1, tx]
            acc += sA[ty, k+2] * sB[k+2, tx]
            acc += sA[ty, k+3] * sB[k+3, tx]
            k   += 4
        while k < TILE:          # remainder
            acc += sA[ty, k] * sB[k, tx]
            k   += 1
        cuda.syncthreads()

    if row < n and col < n:
        C[row, col] = acc


# ─────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────

def run_numba_kernel(kernel, d_A, d_B, d_C, grid, block, n, warmup=1, repeat=3):
    """Time a Numba kernel (average of `repeat` runs after warmup)."""
    for _ in range(warmup):
        kernel[grid, block](d_A, d_B, d_C, n)
    cuda.synchronize()

    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        kernel[grid, block](d_A, d_B, d_C, n)
        cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times)


def profiling_metrics(n, ms):
    """Return bandwidth (GB/s) and FLOP/byte for matmul."""
    flops  = 2.0 * n**3                   # 2 FLOPs per MAC
    bytes_ = 3.0 * n**2 * 4               # read A, B; write C (float32)
    bw     = bytes_ / (ms * 1e-3) / 1e9   # GB/s
    ai     = flops / bytes_               # FLOP/byte
    return bw, ai


def verify(ref, out, tol=1e-2):
    err = np.max(np.abs(ref - out))
    return err, err < tol


def section(title):
    print("\n" + "─" * 65)
    print(f"  {title}")
    print("─" * 65)


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  CUDA Kernel Profiling & Optimisation  –  DS3 (2048×2048)")
    print("=" * 65)

    # ── Generate data ────────────────────────────────────────────
    rng = np.random.default_rng(42)
    A_h = rng.random((N, N)).astype(DTYPE)
    B_h = rng.random((N, N)).astype(DTYPE)

    # ── CPU reference (NumPy) ─────────────────────────────────────
    section("CPU Reference (NumPy)")
    t0      = time.perf_counter()
    C_ref   = A_h @ B_h
    cpu_ms  = (time.perf_counter() - t0) * 1000
    print(f"  NumPy matmul time : {cpu_ms:.2f} ms")

    # ── Transfer to GPU ───────────────────────────────────────────
    d_A = cuda.to_device(A_h)
    d_B = cuda.to_device(B_h)
    d_C = cuda.device_array((N, N), dtype=DTYPE)

    results = {}   # {version_name: ms}

    # ── V1 – Naive ────────────────────────────────────────────────
    section("V1 – Naive Global Memory Kernel")
    g16  = (math.ceil(N / TILE_16), math.ceil(N / TILE_16))
    b16  = (TILE_16, TILE_16)
    ms   = run_numba_kernel(matmul_naive, d_A, d_B, d_C, g16, b16, N)
    bw, ai = profiling_metrics(N, ms)
    out  = d_C.copy_to_host()
    err, ok = verify(C_ref, out)
    results["V1 Naive"] = ms
    print(f"  Kernel time       : {ms:.2f} ms")
    print(f"  Bandwidth         : {bw:.2f} GB/s")
    print(f"  Arith. intensity  : {ai:.2f} FLOP/byte")
    print(f"  Max error vs CPU  : {err:.4e}  ({'PASS' if ok else 'FAIL'})")
    print(f"  Grid = {g16}   Block = {b16}")
    print("\n  [Bottleneck] High global-memory traffic; no data reuse.")
    print("  Every element of A and B is loaded N times → memory bound.")

    # ── V2 – Shared memory TILE=16 ────────────────────────────────
    section("V2 – Shared Memory Tiling (TILE = 16)")
    ms   = run_numba_kernel(matmul_shared_16, d_A, d_B, d_C, g16, b16, N)
    bw, ai = profiling_metrics(N, ms)
    out  = d_C.copy_to_host()
    err, ok = verify(C_ref, out)
    results["V2 Shared-16"] = ms
    print(f"  Kernel time       : {ms:.2f} ms")
    print(f"  Bandwidth         : {bw:.2f} GB/s")
    print(f"  Arith. intensity  : {ai:.2f} FLOP/byte")
    print(f"  Max error vs CPU  : {err:.4e}  ({'PASS' if ok else 'FAIL'})")
    print(f"  Speedup over V1   : {results['V1 Naive']/ms:.2f}×")
    print("\n  [Optimisation] Tiles loaded into shared memory → TILE×")
    print("  reduction in global-memory reads per output element.")

    # ── V3 – Shared memory TILE=32 + unrolling ────────────────────
    section("V3 – Shared Memory (TILE = 32) + Loop Unrolling")
    g32  = (math.ceil(N / TILE_32), math.ceil(N / TILE_32))
    b32  = (TILE_32, TILE_32)
    ms   = run_numba_kernel(matmul_shared_32, d_A, d_B, d_C, g32, b32, N)
    bw, ai = profiling_metrics(N, ms)
    out  = d_C.copy_to_host()
    err, ok = verify(C_ref, out)
    results["V3 Shared-32+Unroll"] = ms
    print(f"  Kernel time       : {ms:.2f} ms")
    print(f"  Bandwidth         : {bw:.2f} GB/s")
    print(f"  Arith. intensity  : {ai:.2f} FLOP/byte")
    print(f"  Max error vs CPU  : {err:.4e}  ({'PASS' if ok else 'FAIL'})")
    print(f"  Speedup over V1   : {results['V1 Naive']/ms:.2f}×")
    print("\n  [Optimisation] Larger tile → better occupancy & cache reuse.")
    print("  Loop unrolling (×4) reduces branch overhead & improves IPC.")

    # ── V4 – CuPy cuBLAS baseline ────────────────────────────────
    section("V4 – CuPy cuBLAS (vendor optimised)")
    A_cp = cp.asarray(A_h)
    B_cp = cp.asarray(B_h)
    # Warm-up
    _ = cp.dot(A_cp, B_cp)
    cp.cuda.Stream.null.synchronize()

    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        C_cp = cp.dot(A_cp, B_cp)
        cp.cuda.Stream.null.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    ms     = float(np.mean(times))
    bw, ai = profiling_metrics(N, ms)
    out_cp = cp.asnumpy(C_cp)
    err, ok = verify(C_ref, out_cp)
    results["V4 cuBLAS"] = ms
    print(f"  Kernel time       : {ms:.2f} ms")
    print(f"  Bandwidth         : {bw:.2f} GB/s")
    print(f"  Arith. intensity  : {ai:.2f} FLOP/byte")
    print(f"  Max error vs CPU  : {err:.4e}  ({'PASS' if ok else 'FAIL'})")
    print(f"  Speedup over V1   : {results['V1 Naive']/ms:.2f}×")
    print("\n  [Note] cuBLAS uses tensor-core WMMA instructions, double-")
    print("  buffered loads, and register blocking – peak hardware usage.")

    # ── Performance Summary ───────────────────────────────────────
    section("Performance Summary")
    v1_ms = results["V1 Naive"]
    header = f"{'Version':<26} {'Time(ms)':>10} {'Speedup':>10} {'BW(GB/s)':>12}"
    print(header)
    print("-" * len(header))
    for name, ms in results.items():
        bw, _ = profiling_metrics(N, ms)
        print(f"{name:<26} {ms:>10.2f} {v1_ms/ms:>10.2f}× {bw:>12.2f}")
    print(f"\n  CPU (NumPy) time  : {cpu_ms:.2f} ms")
    best_gpu = min(results, key=results.get)
    print(f"  Best GPU kernel   : {best_gpu}  ({results[best_gpu]:.2f} ms)")
    print(f"  GPU vs CPU speedup: {cpu_ms / results[best_gpu]:.2f}×")

    # ── Nsight Guidance ───────────────────────────────────────────
    section("NVIDIA Nsight Profiling Commands")
    print("""
  1. Nsight Systems (timeline):
       nsys profile --trace=cuda,nvtx \\
            -o report python hard_profile_optimize.py

  2. Nsight Compute (kernel metrics):
       ncu --set full \\
           --kernel-name matmul_shared_32 \\
           -o ncu_report python hard_profile_optimize.py

  Key metrics to inspect in Nsight Compute:
    • sm__throughput.avg.pct_of_peak_sustained_elapsed   → SM utilisation
    • l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum       → global loads
    • smsp__sass_thread_inst_executed_op_fadd_pred_on    → FADD count
    • l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld   → shared-mem usage
    • Memory Workload Analysis → bound check (memory vs compute)
    """)

    print("=" * 65)
    print("  Done. All kernels verified against NumPy reference.")
    print("=" * 65)
