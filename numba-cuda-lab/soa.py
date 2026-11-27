import numpy as np
from numba import cuda

NUM_THREADS = 256
IMG_SIZE = 104857600

# 1. 定义 SoA 架构的 CUDA Kernel
@cuda.jit
def complicated_calculation_soa_kernel(d_r, d_g, d_b, d_hue, d_saturation, d_maxVal, d_minVal, d_finalVal):
    i = cuda.grid(1)
    if i < d_r.shape[0]:
        # SoA 优势：连续的线程访问连续的显存地址，触发完美的全局内存合并 (Coalesced Access)
        grayscale = (d_r[i] + d_g[i] + d_b[i]) // d_maxVal[i]
        hue_sat = (d_hue[i] * d_saturation[i]) // d_minVal[i]
        d_finalVal[i] = grayscale * hue_sat

def init_and_copy_data(img_size):
    # 使用独立的一维 NumPy 数组（SoA 核心体现）
    rng_r = np.random.default_rng(1234)
    rng_g = np.random.default_rng(5678)
    rng_b = np.random.default_rng(9012)
    rng_hue = np.random.default_rng(1111)
    rng_sat = np.random.default_rng(2222)

    h_r = rng_r.integers(0, 256, size=img_size, dtype=np.int32)
    h_g = rng_g.integers(0, 256, size=img_size, dtype=np.int32)
    h_b = rng_b.integers(0, 256, size=img_size, dtype=np.int32)
    h_hue = rng_hue.integers(0, 361, size=img_size, dtype=np.int32)
    h_saturation = rng_sat.integers(0, 101, size=img_size, dtype=np.int32)
    
    # 填充固定值与输出槽
    h_maxVal = np.full(img_size, 3, dtype=np.int32)
    h_minVal = np.full(img_size, 2, dtype=np.int32)
    h_finalVal = np.zeros(img_size, dtype=np.int32)

    print("SoA Data successfully initialized on Host.")

    # 统一拷贝到设备端（GPU）
    d_r = cuda.to_device(h_r)
    d_g = cuda.to_device(h_g)
    d_b = cuda.to_device(h_b)
    d_hue = cuda.to_device(h_hue)
    d_saturation = cuda.to_device(h_saturation)
    d_maxVal = cuda.to_device(h_maxVal)
    d_minVal = cuda.to_device(h_minVal)
    d_finalVal = cuda.to_device(h_finalVal)

    return d_r, d_g, d_b, d_hue, d_saturation, d_maxVal, d_minVal, d_finalVal

def complicated_calculation():
    # 1. 在 GPU 上分配并初始化数据
    d_r, d_g, d_b, d_hue, d_saturation, d_maxVal, d_minVal, d_finalVal = init_and_copy_data(IMG_SIZE)

    num_blocks = (IMG_SIZE + NUM_THREADS - 1) // NUM_THREADS

    # warm up
    complicated_calculation_soa_kernel[num_blocks, NUM_THREADS](
        d_r, d_g, d_b, d_hue, d_saturation, d_maxVal, d_minVal, d_finalVal
    )

    # 2. 使用 Numba CUDA Event 进行精准计时
    d_r, d_g, d_b, d_hue, d_saturation, d_maxVal, d_minVal, d_finalVal = init_and_copy_data(IMG_SIZE)

    start_event = cuda.event()
    end_event = cuda.event()

    start_event.record()
    
    # 启动 Kernel（传入各个独立的指针/数组）
    complicated_calculation_soa_kernel[num_blocks, NUM_THREADS](
        d_r, d_g, d_b, d_hue, d_saturation, d_maxVal, d_minVal, d_finalVal
    )
    
    end_event.record()
    end_event.synchronize()

    milliseconds = cuda.event_elapsed_time(start_event, end_event)

    # 3. 将结果拷回 Host（对应 C++ 中只拷贝 finalVal 通道）
    h_finalVal_result = d_finalVal.copy_to_host()

    # Numba/Python 会自动由垃圾回收机制释放 GPU 显存，无需手动 cudaFree

    print(f"GPU kernel time: {milliseconds:.4f} ms")

def main():
    complicated_calculation()

if __name__ == "__main__":
    main()