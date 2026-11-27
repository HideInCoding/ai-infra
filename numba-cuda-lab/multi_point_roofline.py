import numpy as np
from numba import cuda


# 1. 极低算术强度：朴素向量加法（纯内存受限区 Memory-bound）
@cuda.jit
def memory_bound_kernel(a, b, c):
    idx = cuda.grid(1)
    if idx < a.size:
        # 每个线程：读2个数，做1次加法，写1个数（算术强度极低）
        c[idx] = a[idx] + b[idx]


# 2. 中等算术强度：加入简单的算术折算（混合区）
@cuda.jit
def mixed_bound_kernel(a, b, c):
    idx = cuda.grid(1)
    if idx < a.size:
        val = a[idx] + b[idx]
        # 增加一些浮点计算，但不增加访存
        for _ in range(16):
            val = val * np.float32(1.0001) + np.float32(0.0001)
        c[idx] = val


# 3. 高算术强度：密集计算核（计算受限区 Compute-bound）
@cuda.jit
def compute_bound_kernel(a, b, c):
    idx = cuda.grid(1)
    if idx < a.size:
        val = a[idx] + b[idx]
        # 大量循环计算，高度复用数据，极高算术强度
        for _ in range(256):
            val = val * val + val - np.float32(1.234)
            val = val / (val + np.float32(2.0))
        c[idx] = val


def main():
    n = 2_000_000
    a = np.ones(n, dtype=np.float32)
    b = np.ones(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)

    d_a = cuda.to_device(a)
    d_b = cuda.to_device(b)
    d_c = cuda.to_device(c)

    threads_per_block = 256
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block

    print("Running multi-point roofline kernels...")
    
    # 依次执行三种不同算术强度的 Kernel，NCU 会为每一个 Kernel 单独采集并生成一个点
    for _ in range(10):
        memory_bound_kernel[blocks_per_grid, threads_per_block](d_a, d_b, d_c)
        mixed_bound_kernel[blocks_per_grid, threads_per_block](d_a, d_b, d_c)
        compute_bound_kernel[blocks_per_grid, threads_per_block](d_a, d_b, d_c)

    cuda.synchronize()
    print("All kernels executed successfully.")


if __name__ == "__main__":
    main()