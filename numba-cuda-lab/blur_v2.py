import sys
import numpy as np
from PIL import Image
from numba import cuda

BLUR_SIZE = 2

# 1. 针对 2D 单通道平面的 CUDA 核函数 (输入输出均为 H x W 的 2D 数组)
@cuda.jit
def blurKernel(d_input, d_output):
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    H, W = d_output.shape
    
    if row < H and col < W:
        pixelValue = 0.0
        pixels = 0
        for blurRow in range(-BLUR_SIZE, BLUR_SIZE + 1):
            curRow = row + blurRow
            for blurCol in range(-BLUR_SIZE, BLUR_SIZE + 1):
                curCol = col + blurCol
                if curRow >= 0 and curRow < H and curCol >= 0 and curCol < W:
                    # 直接使用 2D 多维索引，免去一维线性偏移计算 (curRow * W + curCol)
                    pixelValue += d_input[curRow, curCol]
                    pixels += 1
        d_output[row, col] = pixelValue / pixels

# 2. 对应 C++ 的 host_blur (适配 2D 单通道平面)
def host_blur(input_ptr, output_ptr, W, H):
    for y in range(H):
        for x in range(W):
            pixel_value = 0.0
            pixel_count = 0
            for blurRow in range(-BLUR_SIZE, BLUR_SIZE + 1):
                curRow = y + blurRow
                for blurCol in range(-BLUR_SIZE, BLUR_SIZE + 1):
                    curCol = x + blurCol
                    if curRow >= 0 and curRow < H and curCol >= 0 and curCol < W:
                        pixel_value += input_ptr[curRow, curCol]
                        pixel_count += 1
            output_ptr[y, x] = pixel_value / pixel_count

# 3. 对应 C++ 的 read_img (保持与之前一致的 CHW 平铺或结构转换)
def read_img(input_path, W, H, C):
    try:
        img = Image.open(input_path).convert('RGB')
        arr = np.array(img, dtype=np.float32)
        H, W, C = arr.shape
        arr_chw = np.transpose(arr, (2, 0, 1))
        return arr_chw.flatten(), W, H, C
    except Exception as e:
        print(f"Error reading image: {e}")
        sys.exit(1)

# 4. 对应 C++ 的 write_img
def write_img(output_path, img_data, W, H, C):
    try:
        arr_chw = img_data.reshape(C, H, W)
        arr_hwc = np.transpose(arr_chw, (1, 2, 0))
        arr_hwc = np.clip(arr_hwc, 0, 255).astype(np.uint8)
        img_out = Image.fromarray(arr_hwc, mode='RGB')
        img_out.save(output_path)
    except Exception as e:
        print(f"Write Image Error: {e}")

# --- 主函数 ---
def main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} input.png output.png")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    W, H, C = 0, 0, 0
    h_in, W, H, C = read_img(input_path, W, H, C)
    
    N = W * H * C
    h_out = np.zeros(N, dtype=np.float32)

    # 分配 GPU 显存并传输数据
    d_in = cuda.to_device(h_in)
    d_out = cuda.device_array(N, dtype=np.float32)

    # CPU 端验证计算 (使用 2D 视图进行验证)
    h_out2 = np.zeros(N, dtype=np.float32)
    for c in range(C):
        offset = c * W * H
        # 通过 reshape 传给 host_blur 保持 H x W 的 2D 结构
        host_blur(
            h_in[offset:offset + W * H].reshape(H, W), 
            h_out2[offset:offset + W * H].reshape(H, W), 
            W, H
        )

    # 配置线程块与网格大小
    block_width = 32
    block_height = 32
    block_dim = (block_width, block_height, 1)
    grid_dim = (
        (W + block_width - 1) // block_width,
        (H + block_height - 1) // block_height,
        1
    )    

    # 循环每个通道：利用 NumPy/Numba 的 reshape(H, W) 将一维切片包装成 2D DeviceNDArray 传入核函数
    for c in range(C):
        offset = c * W * H
        # 切片后直接 reshape 为 (H, W) 2D 视图，让核函数享受多维数组下标的便利
        d_in_2d = d_in[offset:offset + W * H].reshape(H, W)
        d_out_2d = d_out[offset:offset + W * H].reshape(H, W)
        
        blurKernel[grid_dim, block_dim](d_in_2d, d_out_2d)

    cuda.synchronize()

    # 拷回主机端
    h_out = d_out.copy_to_host()

    # 使用 np.testing.assert_allclose 对比验证
    np.testing.assert_allclose(h_out, h_out2, rtol=1e-5, atol=1e-5)
    print("验证成功：GPU 模糊结果与 CPU 完全一致！")

    # 写出图像
    write_img(output_path, h_out2, W, H, C)
    print(f"模糊图像已成功保存至: {output_path}")

if __name__ == "__main__":
    main()