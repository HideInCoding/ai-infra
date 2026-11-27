import numpy as np
from numba import cuda

# 1. 定义 CUDA 核函数 (Kernel)
@cuda.jit
def vector_add_kernel(a, b, c):
    # 获取当前线程在所有线程网格中的一维绝对索引
    # i = cuda.grid(1)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    
    
    # 边界检查：防止当数据量 N 不能被 block 大小整除时，多余的线程发生越界访问
    if i < c.size:
        c[i] = a[i] + b[i]

# 2. 封装运行函数，支持不同的 shape
def run_vector_add(N):
    print(f"\n--- 正在测试 Shape: N = {N} ---")
    
    # 生成主机端（CPU）测试数据
    a = np.random.rand(N).astype(np.float32)
    b = np.random.rand(N).astype(np.float32)
    
    # 将数据从主机内存拷贝到设备显存 (Device)
    d_a = cuda.to_device(a)
    d_b = cuda.to_device(b)
    d_c = cuda.device_array_like(a) # 在 GPU 上分配结果显存
    
    # 配置线程层级结构
    threads_per_block = 256  # 每个 Block 包含 256 个线程（通常为 32 的倍数）
    # 向上取整计算需要的 Block 数量，确保能覆盖所有元素
    blocks_per_grid = (N + (threads_per_block - 1)) // threads_per_block
    
    # 3. 启动 CUDA 核函数
    vector_add_kernel[blocks_per_grid, threads_per_block](d_a, d_b, d_c)
    
    # 同步设备，确保计算完成（Numba 默认在拷贝回主机时会自动同步，显式调用更安全）
    cuda.synchronize()
    
    # 4. 将计算结果从设备显存拷贝回主机内存
    c = d_c.copy_to_host()
    
    # 5. 使用 NumPy 进行正确性验证
    expected = a + b
    np.testing.assert_allclose(c, expected, rtol=1e-5, atol=1e-5)
    print(f"Shape N = {N} 验证通过！计算结果正确。")

if __name__ == "__main__":
    print("hello")
    # 测试不同的 Shape（包含非 2 的幂次、奇特大小、小规模及大规模数据）
    test_shapes = [
        100,       # 小规模，不能被 256 整除
        1024,      # 标准 2 的幂次，刚好被 256 整除
        50000,     # 中等规模
        1048576    # 大规模（约 100 万个元素）
    ]
    
    for shape in test_shapes:
        run_vector_add(shape)