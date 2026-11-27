import torch
import triton
import triton.language as tl
import os

# 1. 确保在代码中或者运行前开启解释器模式（这里用代码直接设置，也可以在终端设 TRITON_INTERPRET=1）
os.environ["TRITON_INTERPRET"] = "1"

@triton.jit
def add_kernel(
    x_ptr,  # 输入向量 x 的指针
    y_ptr,  # 输入向量 y 的指针
    output_ptr,  # 输出向量的指针
    n_elements,  # 向量总长度
    BLOCK_SIZE: tl.constexpr,  # 每个块处理的元素个数
):
    # 获取当前 Program 的 ID (相当于 CUDA 的 blockIdx.x)
    pid = tl.program_id(axis=0)
    
    # 计算当前 block 负责处理的数据偏移量
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    # 创建一个掩码，防止越界访问（当 n_elements 不是 BLOCK_SIZE 整数倍时）
    mask = offsets < n_elements
    
    # 加载数据（如果超出 n_elements，对应位置设为 0）
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    
    # -------------------------------------------------------------
    # 【调试断点位置】
    # 当设置了 TRITON_INTERPRET=1 时，你可以取消下面这行 pdb 的注释，
    # 或者直接在下面写 print(x)，进行单步调试。
    # -------------------------------------------------------------
    # import pdb; pdb.set_trace()
    
    print(f"--- [CPU Interpreter] Block {pid} ---")
    print("x values:", x)
    print("y values:", y)
    
    # 执行加法
    output = x + y
    
    # 写回结果
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor):
    # 分配输出张量
    output = torch.empty_like(x)
    n_elements = output.numel()
    
    # 定义 Grid 大小（启动多少个 Block）
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    # 调用 Triton Kernel
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return output


if __name__ == "__main__":
    print("=== 开始执行 Triton 调试脚本 ===")
    
    # 准备测试数据
    torch.manual_seed(0)
    size = 32
    x = torch.randn(size, device='cpu')
    y = torch.randn(size, device='cpu')
    
    # 运行算子
    output = add(x, y)
    
    # 验证结果
    expected = x + y
    max_diff = torch.max(torch.abs(output - expected))
    print(f"计算完成！最大误差: {max_diff.item():.6f}")
    
    assert max_diff < 1e-5, "结果不一致！"
    print("测试通过！")