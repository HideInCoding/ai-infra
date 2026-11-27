import argparse
import time
import numpy as np
from numba import cuda

def matrix_multipy_host(m1, m2, m3, M, N, P):
    # 将一维平铺数组转换为对应形状的 2D NumPy 矩阵视图
    mat1 = m1.reshape(M, N)
    mat2 = m2.reshape(N, P)
    
    # 使用 NumPy 底层优化好的矩阵乘法 (@) 计算结果，并直接写入目标数组
    result = mat1 @ mat2
    m3[:] = result.flatten()

# 2. 对应 C++ 的 MatrixMulKernel
@cuda.jit
def MatrixMulKernel(m1, m2, m3, M, N, P):
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x

    if row < M and col < P:
        sum_val = 0.0
        for k in range(N):
            sum_val += m1[row * N + k] * m2[k * P + col]
        m3[row * P + col] = sum_val

def main():
    # 使用 argparse 构建现代化的命令行参数解析
    parser = argparse.ArgumentParser(description="Numba CUDA Matrix Multiplication Example")
    parser.add_argument("-m", "--M", type=int, default=2000, help="Number of rows in matrix A and C")
    parser.add_argument("-n", "--N", type=int, default=1000, help="Number of cols in A / rows in B")
    parser.add_argument("-p", "--P", type=int, default=3000, help="Number of cols in matrix B and C")
    parser.add_argument("--seed", type=int, default=1234, help="Random number generator seed")
    parser.add_argument("--repeat", type=int, default=1, help="Number of repetition runs")
    args = parser.parse_args()

    # 提取参数变量名，保持与原代码完全一致
    M = args.M
    N = args.N
    P = args.P
    seed = args.seed
    repeat = args.repeat

    print(f"M: {M}, N: {N}, P: {P}")
    print(f"seed: {seed}, repeat: {repeat}")

    for r in range(repeat):
        rng = np.random.default_rng(seed)
        m1 = rng.uniform(-1.0, 1.0, size=(M * N,)).astype(np.float32)
        m2 = rng.uniform(-1.0, 1.0, size=(N * P,)).astype(np.float32)
        m3 = np.zeros(M * P, dtype=np.float32)

        # --- CPU 端计算与计时 ---
        start_time = time.perf_counter()
        matrix_multipy_host(m1, m2, m3, M, N, P)
        end_time = time.perf_counter()
        time1 = (end_time - start_time) * 1000.0  # 毫秒
        print(f"##{r} cpu time: {time1:.4f} ms.")

        m4 = np.zeros(M * P, dtype=np.float32)
        
        # --- GPU 端准备与执行 ---
        start_time = time.perf_counter()

        d_m1 = cuda.to_device(m1)
        d_m2 = cuda.to_device(m2)
        d_m3 = cuda.device_array(M * P, dtype=np.float32)

        block_width = 32
        block_height = 32
        block_dim = (block_width, block_height, 1)
        grid_dim = (
            (P + block_width - 1) // block_width,
            (M + block_height - 1) // block_height,
            1
        )

        event_start = cuda.event()
        event_stop = cuda.event()

        event_start.record()
        MatrixMulKernel[grid_dim, block_dim](d_m1, d_m2, d_m3, M, N, P)
        event_stop.record()
        
        cuda.synchronize()
        milliseconds = cuda.event_elapsed_time(event_start, event_stop)

        m4 = d_m3.copy_to_host()

        end_time = time.perf_counter()
        time2 = (end_time - start_time) * 1000.0  # 总 GPU 端到端时间 (ms)

        print(f"##{r} kernel time: {milliseconds:.4f} ms.")
        print(f"##{r} gpu time: {time2:.4f} ms.")

        np.testing.assert_allclose(m3, m4, rtol=1e-4, atol=1e-4)
        print(f"##{r} 验证成功：GPU 与 CPU 结果一致！")

if __name__ == "__main__":
    main()