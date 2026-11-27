import sys
import numpy as np
from PIL import Image
from numba import cuda

BLUR_SIZE = 2

# 1. 对应 C++ 的 blurKernel
@cuda.jit
def blurKernel(input_ptr, output_ptr, w, h):
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if row < h and col < w:
        pixelValue = 0.0
        pixels = 0
        for blurRow in range(-BLUR_SIZE, BLUR_SIZE + 1):
            curRow = row + blurRow
            for blurCol in range(-BLUR_SIZE, BLUR_SIZE + 1):
                curCol = col + blurCol
                if curRow >= 0 and curRow < h and curCol >= 0 and curCol < w:
                    pixelValue += input_ptr[curRow * w + curCol]
                    pixels += 1
        output_ptr[row * w + col] = pixelValue / pixels

# 2. 对应 C++ 的 host_blur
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
                        pixel_value += input_ptr[curRow * W + curCol]
                        pixel_count += 1
            output_ptr[y * W + x] = pixel_value / pixel_count

# 3. 对应 C++ 的 read_img (使用 PIL 读取，并转化为与原 CImg 一致的通道连续平面布局 CHW)
def read_img(input_path, W, H, C):
    try:
        img = Image.open(input_path).convert('RGB')
        # PIL 读取为 (H, W, C)，原 C++ CImg 采用通道连续存储 (C, H, W)
        arr = np.array(img, dtype=np.float32)
        H, W, C = arr.shape
        # 转置为 (C, H, W) 并平铺成一维数组，与原 C++ 内存布局完全一致
        arr_chw = np.transpose(arr, (2, 0, 1))
        return arr_chw.flatten(), W, H, C
    except Exception as e:
        print(f"Error reading image: {e}")
        sys.exit(1)

# 4. 对应 C++ 的 write_img (使用 PIL 保存)
def write_img(output_path, img_data, W, H, C):
    try:
        # 将一维连续数组还原为 (C, H, W)，再转回 (H, W, C) 给 PIL 处理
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

    # CPU 端验证计算
    h_out2 = np.zeros(N, dtype=np.float32)
    for c in range(C):
        offset = c * W * H
        host_blur(h_in[offset:offset + W * H], h_out2[offset:offset + W * H], W, H)

    # 配置线程块与网格大小
    block_width = 32
    block_height = 32
    block_dim = (block_width, block_height, 1)
    grid_dim = (
        (W + block_width - 1) // block_width,
        (H + block_height - 1) // block_height,
        1
    )    

    # 循环每个通道，利用 Numba 的切片视图传入对应的显存偏移位置（完美对应 d_in + offset）
    for c in range(C):
        offset = c * W * H
        blurKernel[grid_dim, block_dim](d_in[offset:], d_out[offset:], W, H)

    cuda.synchronize()

    # 拷回主机端
    h_out = d_out.copy_to_host()

    # 使用 np.testing.assert_allclose 替代自定义 vectors_are_approximately_equal
    np.testing.assert_allclose(h_out, h_out2, rtol=1e-5, atol=1e-5)
    print("验证成功：GPU 模糊结果与 CPU 完全一致！")

    # 写出图像
    write_img(output_path, h_out2, W, H, C)
    print(f"模糊图像已成功保存至: {output_path}")

if __name__ == "__main__":
    main()