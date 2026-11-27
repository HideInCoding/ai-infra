import time
import numpy as np
from numba import cuda

blur_size = 5

# 1. 原循环顺序内核：外层 dx，内层 dy（非连续访存）
@cuda.jit
def average_filter_kernel_original(gray_image, blurred_image):
    x, y = cuda.grid(2)
    if x < gray_image.shape[1] and y < gray_image.shape[0]:
        sum_val = 0.0
        # 外层 dx，内层 dy
        for dx in range(-blur_size, blur_size + 1):
            for dy in range(-blur_size, blur_size + 1):
                x_idx = x + dx
                y_idx = y + dy
                if 0 <= x_idx < gray_image.shape[1] and 0 <= y_idx < gray_image.shape[0]:
                    sum_val += gray_image[y_idx, x_idx]
        blurred_image[y, x] = sum_val / (2 * blur_size + 1) ** 2

# 2. 优化后循环顺序内核：外层 dy，内层 dx（连续访存 / 空间局部性更好）
@cuda.jit
def average_filter_kernel_optimized(gray_image, blurred_image):
    x, y = cuda.grid(2)
    if x < gray_image.shape[1] and y < gray_image.shape[0]:
        sum_val = 0.0
        # 外层 dy，内层 dx
        for dy in range(-blur_size, blur_size + 1):
            y_idx = y + dy
            for dx in range(-blur_size, blur_size + 1):
                x_idx = x + dx
                if 0 <= x_idx < gray_image.shape[1] and 0 <= y_idx < gray_image.shape[0]:
                    sum_val += gray_image[y_idx, x_idx]
        blurred_image[y, x] = sum_val / (2 * blur_size + 1) ** 2

def benchmark():
    # 图像尺寸设置（模拟高分辨率图像）
    height, width = 4096, 4096
    print(f"正在生成测试图像，分辨率: {width} x {height}...")
    
    # 随机生成主机端输入数据（模拟灰度图像，取值 0-255）
    host_image = np.random.randint(0, 256, size=(height, width), dtype=np.int32).astype(np.float32)
    
    # 预分配设备端内存并拷贝数据
    d_gray_image = cuda.to_device(host_image)
    d_blurred_original = cuda.device_array((height, width), dtype=np.float32)
    d_blurred_optimized = cuda.device_array((height, width), dtype=np.float32)
    
    # 设置线程块与网格大小 (16x16 线程每块)
    blockdim = (16, 16)
    griddim = (
        (width + blockdim[0] - 1) // blockdim[0],
        (height + blockdim[1] - 1) // blockdim[1]
    )
    
    # 预热 (Warm-up) 以消除 JIT 编译和初始化开销
    average_filter_kernel_original[griddim, blockdim](d_gray_image, d_blurred_original)
    cuda.synchronize()
    
    iterations = 50  # 重复多次取平均以确保准确性
    
    # --- 测试 1：原循环顺序 (Original) ---
    start_event = cuda.event()
    end_event = cuda.event()
    
    start_event.record()
    for _ in range(iterations):
        average_filter_kernel_original[griddim, blockdim](d_gray_image, d_blurred_original)
    end_event.record()
    end_event.synchronize()
    
    time_original_ms = cuda.event_elapsed_time(start_event, end_event) / iterations
    
    # --- 测试 2：优化后循环顺序 (Optimized) ---
    start_event.record()
    for _ in range(iterations):
        average_filter_kernel_optimized[griddim, blockdim](d_gray_image, d_blurred_optimized)
    end_event.record()
    end_event.synchronize()
    
    time_optimized_ms = cuda.event_elapsed_time(start_event, end_event) / iterations
    
    # 验证计算结果是否一致
    res_orig = d_blurred_original.copy_to_host()
    res_opt = d_blurred_optimized.copy_to_host()
    max_diff = np.max(np.abs(res_orig - res_opt))
    
    print("\n--- 性能测试结果 ---")
    print(f"原循环顺序耗时 (Original) : {time_original_ms:.4f} ms")
    print(f"优化循环顺序耗时 (Optimized): {time_optimized_ms:.4f} ms")
    print(f"性能提升 (Speedup)        : {time_original_ms / time_optimized_ms:.2f}x")
    print(f"两者的最大绝对误差        : {max_diff} (应接近 0)")

if __name__ == "__main__":
    benchmark()