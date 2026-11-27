import sys
import numpy as np
from PIL import Image
from numba import cuda

# 1. 定义 CUDA 核函数 (Kernel)
@cuda.jit
def color_to_grayscale_conversion(d_input, d_output, W, H):
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    
    if col < W and row < H:
        index = row * W + col
        rgbOffset = index * 3
        
        r = d_input[rgbOffset]
        g = d_input[rgbOffset + 1]
        b = d_input[rgbOffset + 2]
        
        d_output[index] = 0.2126 * r + 0.7152 * g + 0.0722 * b

# 2. CPU 端的灰度计算函数（用于结果验证）
def host_grey(input_img, W, H):
    output_img = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            idx = (y * W + x) * 3
            r = input_img[idx]
            g = input_img[idx + 1]
            b = input_img[idx + 2]
            output_img[y, x] = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return output_img.flatten()

# 3. 主函数逻辑
def main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} input.png output.png")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    # 使用 PIL 读取图片并转换为 RGB 模式
    try:
        img = Image.open(input_path).convert('RGB')
    except Exception as e:
        print(f"PIL Error: {e}")
        sys.exit(1)

    W, H = img.size
    h_in = np.array(img, dtype=np.float32).flatten()
    
    N = W * H

    # 将数据从主机内存拷贝到 GPU 设备显存
    d_in = cuda.to_device(h_in)
    d_out = cuda.device_array(N, dtype=np.float32)

    # 配置线程层级结构 (Block 和 Grid)
    block_width = 32
    block_height = 32
    block_dim = (block_width, block_height, 1)
    
    grid_dim = (
        (W + block_width - 1) // block_width,
        (H + block_height - 1) // block_height,
        1
    )

    # 启动 CUDA 核函数
    color_to_grayscale_conversion[grid_dim, block_dim](d_in, d_out, W, H)
    cuda.synchronize()

    # 将计算结果从设备显存拷贝回主机内存
    h_out = d_out.copy_to_host()

    # CPU 端计算参考结果
    h_out2 = host_grey(h_in, W, H)

    # === 使用 NumPy 的内置函数进行浮点数精度验证 ===
    np.testing.assert_allclose(h_out, h_out2, rtol=1e-5, atol=1e-5)
    print("验证成功：GPU 计算结果与 CPU 完全一致！")

    # 保存结果图片
    img_gray_data = np.clip(h_out.reshape(H, W), 0, 255).astype(np.uint8)
    Image.fromarray(img_gray_data, mode='L').save(output_path)
    print(f"灰度图像已成功保存至: {output_path}")

if __name__ == "__main__":
    main()