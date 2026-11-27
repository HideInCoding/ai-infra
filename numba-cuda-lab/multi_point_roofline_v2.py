
import math
import numpy as np
from numba import cuda, float32


# ============================================================
# Configuration
# ============================================================

N = 2_000_000

BLOCK_SIZE = 256

ACCUMULATORS = 8
UNROLL = 8

TOTAL_FMA_PER_THREAD = 2048
FMA_PER_ACCUMULATOR = TOTAL_FMA_PER_THREAD // ACCUMULATORS

OUTER_ITERATIONS = FMA_PER_ACCUMULATOR // UNROLL

REPEAT = 20
WARMUP = 5

C_MULT = np.float32(1.00001)
C_ADD = np.float32(0.00002)


# ============================================================
# CUDA Kernel
# ============================================================

@cuda.jit(fastmath=True)
def fp32_kernel(a, b, c):
    idx = cuda.grid(1)

    if idx >= a.size:
        return

    # Global memory load
    base = a[idx] + b[idx]

    # 8 independent accumulators
    x0 = base
    x1 = base * float32(1.1)
    x2 = base * float32(1.2)
    x3 = base * float32(1.3)
    x4 = base * float32(1.4)
    x5 = base * float32(1.5)
    x6 = base * float32(1.6)
    x7 = base * float32(1.7)

    # 32 outer iterations * 8 unrolled iterations
    for _ in range(OUTER_ITERATIONS):

        # Unroll step 1
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 2
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 3
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 4
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 5
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 6
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 7
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

        # Unroll step 8
        x0 = x0 * C_MULT + C_ADD
        x1 = x1 * C_MULT + C_ADD
        x2 = x2 * C_MULT + C_ADD
        x3 = x3 * C_MULT + C_ADD
        x4 = x4 * C_MULT + C_ADD
        x5 = x5 * C_MULT + C_ADD
        x6 = x6 * C_MULT + C_ADD
        x7 = x7 * C_MULT + C_ADD

    # Store result
    c[idx] = (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) * float32(0.125)


# ============================================================
# Benchmark
# ============================================================

def benchmark():

    print("=" * 60)
    print("Numba CUDA FP32 Benchmark")
    print("=" * 60)

    print(f"N:                    {N:,}")
    print(f"Block size:           {BLOCK_SIZE}")
    print(f"Accumulators:         {ACCUMULATORS}")
    print(f"Unroll factor:        {UNROLL}")
    print(f"Outer iterations:     {OUTER_ITERATIONS}")
    print(f"FMA per accumulator:  {FMA_PER_ACCUMULATOR}")
    print(f"FMA per thread:       {TOTAL_FMA_PER_THREAD}")
    print()

    # Allocate host arrays
    h_a = np.random.rand(N).astype(np.float32)
    h_b = np.random.rand(N).astype(np.float32)
    h_c = np.empty_like(h_a)

    # Allocate device arrays
    d_a = cuda.to_device(h_a)
    d_b = cuda.to_device(h_b)
    d_c = cuda.device_array_like(h_c)

    grid_size = (N + BLOCK_SIZE - 1) // BLOCK_SIZE

    print(f"Grid size:            {grid_size}")
    print()

    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    print("Warming up...")

    for _ in range(WARMUP):
        fp32_kernel[grid_size, BLOCK_SIZE](d_a, d_b, d_c)

    cuda.synchronize()

    # --------------------------------------------------------
    # Benchmark using CUDA events
    # --------------------------------------------------------

    start = cuda.event()
    end = cuda.event()

    start.record()

    for _ in range(REPEAT):
        fp32_kernel[grid_size, BLOCK_SIZE](d_a, d_b, d_c)

    end.record()
    end.synchronize()

    total_ms = cuda.event_elapsed_time(start, end)
    avg_ms = total_ms / REPEAT

    # --------------------------------------------------------
    # Performance calculation
    # --------------------------------------------------------

    # Each FMA performs 2 floating-point operations.
    # Each element executes 2048 FMAs.
    FLOPS_PER_ELEMENT = TOTAL_FMA_PER_THREAD * 2

    total_flops = N * FLOPS_PER_ELEMENT

    tflops = total_flops / (avg_ms * 1e-3) / 1e12

    # Two FP32 loads + one FP32 store = 12 bytes per element.
    bytes_per_element = 3 * 4
    total_bytes = N * bytes_per_element

    bandwidth = total_bytes / (avg_ms * 1e-3) / 1e9

    arithmetic_intensity = FLOPS_PER_ELEMENT / bytes_per_element

    print()
    print("=" * 60)
    print("Benchmark Results")
    print("=" * 60)

    print(f"Total benchmark time:  {total_ms:.6f} ms")
    print(f"Average kernel time:   {avg_ms:.6f} ms")
    print(f"FLOPs per element:     {FLOPS_PER_ELEMENT}")
    print(f"Total FLOPs:           {total_flops / 1e9:.3f} GFLOPs")
    print(f"FP32 Performance:      {tflops:.3f} TFLOPS")
    print(f"Algorithmic Bytes:     {total_bytes / 1e6:.3f} MB")
    print(f"Algorithmic BW:        {bandwidth:.3f} GB/s")
    print(f"Arithmetic Intensity:  {arithmetic_intensity:.3f} FLOPs/Byte")

    # --------------------------------------------------------
    # Copy result back
    # --------------------------------------------------------

    d_c.copy_to_host(h_c)

    print()
    print("=" * 60)
    print("Validation")
    print("=" * 60)

    # Use float64 as a reference to avoid accumulating CPU
    # float32 rounding errors.
    base = h_a.astype(np.float64) + h_b.astype(np.float64)

    constants = [
        1.0, 1.1, 1.2, 1.3,
        1.4, 1.5, 1.6, 1.7
    ]

    results = []

    for factor in constants:
        x = base * factor

        for _ in range(FMA_PER_ACCUMULATOR):
            x = x * float(C_MULT) + float(C_ADD)

        results.append(x)

    expected = np.mean(np.stack(results), axis=0)

    max_error = np.max(np.abs(h_c.astype(np.float64) - expected))

    print(f"Expected value[0]:     {expected[0]:.8f}")
    print(f"GPU output[0]:         {h_c[0]:.8f}")
    print(f"Maximum error:         {max_error:.8e}")

    if np.allclose(h_c, expected, rtol=1e-4, atol=1e-5):
        print("PASSED")
    else:
        print("FAILED")

    print("=" * 60)


if __name__ == "__main__":
    benchmark()
 