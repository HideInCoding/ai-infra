from numba import cuda
import numpy as np

BLOCK_SIZE = 256
SM_SIZE = 128

# 1. 编写 Kernel，并在内部申请 Shared Memory
@cuda.jit
def sample_kernel(d_out, n):
    # 在 Kernel 内部静态申请 Shared Memory (大小为 256 个 float32)
    s_arr = cuda.shared.array(SM_SIZE, dtype=np.float32)

    tid = cuda.threadIdx.x
    bid = cuda.blockIdx.x
    i = bid * cuda.blockDim.x + tid

    # 简单的 Shared Memory 读写操作
    if tid < SM_SIZE:
        s_arr[tid] = float(tid)

    cuda.syncthreads()

    if i < n:
        d_out[i] = s_arr[tid % SM_SIZE] * np.float32(2.0)


def main():
    if not cuda.is_available():
        print("No CUDA GPU found!")
        return

    # 获取当前 GPU 设备对象
    dev = cuda.get_current_device()
    print(f"=== 当前 GPU 设备信息: {dev.name.decode('utf-8') if isinstance(dev.name, bytes) else dev.name} ===")

    # 打印影响 Occupancy 的核心硬件限制指标
    try:
        print(f"\n[硬件限制指标]")
        print(f"  - 多处理器数量 (SM Count): {dev.MULTIPROCESSOR_COUNT}")
        print(f"  - 每个 Warp 的线程数 (Warp Size): {dev.WARP_SIZE}")
        print(f"  - 每个 Block 允许的最大线程数: {dev.MAX_THREADS_PER_BLOCK}")
        print(f"  - 每个 SM 允许的最大驻留线程数: {dev.MAX_THREADS_PER_MULTIPROCESSOR}")
        print(f"  - 每个 SM 的最大 32-bit 寄存器数: {dev.MAX_REGISTERS_PER_MULTIPROCESSOR}")
        print(f"  - 每个 Block 的最大 Shared Memory: {dev.MAX_SHARED_MEMORY_PER_BLOCK} bytes")
    except Exception as e:
        print(f"部分硬件属性读取时出错: {e}")

    # 准备输入输出数据
    n = 10240
    threads_per_block = BLOCK_SIZE
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block

    d_out = cuda.device_array(n, dtype=np.float32)

    # 2. 先配置并执行一次 Kernel（触发类型推导与 JIT 编译）
    sample_kernel[blocks_per_grid, threads_per_block](d_out, n)
    cuda.synchronize()

    # 3. 编译完成后，直接查询当前编译变体的硬件资源占用（无需传参）
    try:
        regs = sample_kernel.get_regs_per_thread()
        shmem_static = sample_kernel.get_shared_mem_per_block()
        local_mem = sample_kernel.get_local_mem_per_thread()
        max_threads = sample_kernel.get_max_threads_per_block()

        print(f"\n[当前 Kernel 实际资源占用与编译指标]")
        print(f"  - 每个线程使用的寄存器数量 (Regs/Thread): {regs}")
        print(f"  - 静态 Shared Memory 占用 (Static ShMem/Block): {shmem_static} bytes")
        print(f"  - 每个线程的 Local Memory 占用 (Spill): {local_mem} bytes")
        print(f"  - 受寄存器/ShMem限制的最大线程块大小: {max_threads}")

    except Exception as e:
        print(f"\n获取指标时发生异常: {e}")

    print("\nKernel 执行并统计成功！")


if __name__ == "__main__":
    main()