import sys
import numpy as np
from PIL import Image
from numba import cuda

# 1. 定义 CUDA 核函数 (Kernel) —— 使用多维数组索引
@cuda.jit
def color_to_grayscale_conversion_2d(d_input, d_output):
    # 获取 2D 线程在网格中的绝对坐标
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    
    # 从输出数组中直接获取动态形状 (H, W)
    H, W = d_output.shape
    
    # 边界检查
    if col < W and row < H:
        # 直接通过多维坐标访问 R, G, B 分量（免去手动计算一维偏移）
        r = d_input[row, col, 0]
        g = d_input[row, col, 1]
        b = d_input[row, col, 2]
        
        # 直接写入二维输出矩阵
        d_output[row, col] = 0.2126 * r + 0.7152 * g + 0.0722 * b

# 2. CPU 端的灰度计算函数（用于结果验证，采用多维写法保持一致）
def host_grey(input_img):
    H, W, _ = input_img.shape
    output_img = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            r = input_img[y, x, 0]
            g = input_img[y, x, 1]
            b = input_img[y, x, 2]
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

    # 保持 (H, W, 3) 的多维结构
    h_in = np.array(img, dtype=np.float32)
    H, W, _ = h_in.shape

    # 将多维数据从主机内存拷贝到 GPU 设备显存
    d_in = cuda.to_device(h_in)
    # 在 GPU 上直接分配 (H, W) 的二维空白显存
    d_out = cuda.device_array((H, W), dtype=np.float32)

    # 配置线程层级结构 (Block 和 Grid)
    block_width = 32
    block_height = 32
    block_dim = (block_width, block_height, 1)
    
    grid_dim = (
        (W + block_width - 1) // block_width,
        (H + block_height - 1) // block_height,
        1
    )

    # 启动 CUDA 核函数（无需再传入 W 和 H，核函数内部可通过 .shape 获取）
    color_to_grayscale_conversion_2d[grid_dim, block_dim](d_in, d_out)
    cuda.synchronize()

    # 将计算结果从设备显存拷贝回主机内存（此时为 (H, W) 的二维数组）
    h_out_2d = d_out.copy_to_host()
    h_out = h_out_2d.flatten() # 展平后用于和 CPU 结果做对比

    # CPU 端计算参考结果
    h_out2 = host_grey(h_in)

    # === 使用 NumPy 的内置函数进行浮点数精度验证 ===
    np.testing.assert_allclose(h_out, h_out2, rtol=1e-5, atol=1e-5)
    print("验证成功：GPU 计算结果与 CPU 完全一致！")

    # 保存结果图片
    img_gray_data = np.clip(h_out_2d, 0, 255).astype(np.uint8)
    Image.fromarray(img_gray_data, mode='L').save(output_path)
    print(f"灰度图像已成功保存至: {output_path}")

if __name__ == "__main__":
    main()