import numpy as np
from numba import cuda

NUM_THREADS = 256
IMG_SIZE = 104857600

# 1. 定义与 C++ Coefficients_AOS 完全对应的 NumPy 结构化数据类型
Coefficients_AOS_dtype = np.dtype([
    ('r', np.int32),
    ('b', np.int32),
    ('g', np.int32),
    ('hue', np.int32),
    ('saturation', np.int32),
    ('maxVal', np.int32),
    ('minVal', np.int32),
    ('finalVal', np.int32)
])

# 2. 定义 CUDA Kernel
@cuda.jit
def complicated_calculation_kernel(data):
    # 计算全局线程索引
    i = cuda.grid(1)
    if i < data.shape[0]:
        # 对应 C++ 中的整型除法 (使用 //)
        grayscale = (data[i].r + data[i].g + data[i].b) // data[i].maxVal
        hue_sat = (data[i].hue * data[i].saturation) // data[i].minVal
        data[i].finalVal = grayscale * hue_sat

def init_and_copy_aos_data(img_size):
    # 使用 numpy 的默认随机数生成器（对应 C++ 中的 seed 初始化）
    rng_r = np.random.default_rng(1234)
    rng_g = np.random.default_rng(5678)
    rng_b = np.random.default_rng(9012)
    rng_hue = np.random.default_rng(1111)
    rng_sat = np.random.default_rng(2222)

    # 生成各个独立属性数组 (high 为排他边界，0~255 对应 0~256)
    h_r = rng_r.integers(0, 256, size=img_size, dtype=np.int32)
    h_g = rng_g.integers(0, 256, size=img_size, dtype=np.int32)
    h_b = rng_b.integers(0, 256, size=img_size, dtype=np.int32)
    h_hue = rng_hue.integers(0, 361, size=img_size, dtype=np.int32)
    h_saturation = rng_sat.integers(0, 101, size=img_size, dtype=np.int32)

    # 创建 Host 端的 AoS 结构化数组
    h_aos_data = np.empty(img_size, dtype=Coefficients_AOS_dtype)
    
    # 填充结构化数组
    h_aos_data['r'] = h_r
    h_aos_data['g'] = h_g
    h_aos_data['b'] = h_b
    h_aos_data['hue'] = h_hue
    h_aos_data['saturation'] = h_saturation
    h_aos_data['maxVal'] = 3     # 广播赋值
    h_aos_data['minVal'] = 2     # 广播赋值
    h_aos_data['finalVal'] = 0   # 广播赋值

    print("AoS Data successfully initialized on Host.")
    
    # 异步/直接拷贝到 Device (GPU)
    d_x = cuda.to_device(h_aos_data)
    return d_x

def main():
    # 1. 初始化并拷贝数据到 GPU
    d_x = init_and_copy_aos_data(IMG_SIZE)
    
    # 计算 Grid 和 Block 维度
    threads_per_block = NUM_THREADS
    # 注意：Python 中整型除法用 //，确保向上取整或能够整除
    num_blocks = (IMG_SIZE + threads_per_block - 1) // threads_per_block

    # warm up
    complicated_calculation_kernel[num_blocks, threads_per_block](d_x)


    # 2. 使用 Numba CUDA Event 进行精准耗时统计（对应 C++ cudaEvent）
    d_x = init_and_copy_aos_data(IMG_SIZE)
    start_event = cuda.event()
    end_event = cuda.event()

    start_event.record()
    
    # 执行 Kernel 启动
    complicated_calculation_kernel[num_blocks, threads_per_block](d_x)
    
    end_event.record()
    end_event.synchronize()

    # 计算耗时（毫秒）
    milliseconds = cuda.event_elapsed_time(start_event, end_event)

    # 3. 将结果从 Device 拷贝回 Host
    h_result = d_x.copy_to_host()

    print(f"GPU kernel time: {milliseconds:.4f} ms")

if __name__ == "__main__":
    main()