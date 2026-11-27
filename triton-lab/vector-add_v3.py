# import os
# os.environ["TRITON_INTERPRET"] = "1"

# %%
# 计算核函数 (Compute Kernel)
# -------------------------

import torch  # noqa: I001

import triton
import triton.language as tl

# 获取当前激活的 GPU 设备
DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_kernel(x_ptr,  # 第一个输入向量的指针 (Pointer)
               y_ptr,  # 第二个输入向量的指针 (Pointer)
               output_ptr,  # 输出向量的指针 (Pointer)
               n_elements,  # 向量的总元素大小 (Size)
               BLOCK_SIZE: tl.constexpr,  # 每个程序 (Program/Block) 需要处理的元素数量。
               # 注意：`constexpr` 修饰的参数可以作为编译期常量用于形状推导。
               ):
    # 会有多个“程序”并行处理不同的数据。这里首先获取当前程序的 ID：
    pid = tl.program_id(axis=0)  # 我们使用的是 1D 发射网格 (Grid)，所以 axis 为 0。
    
    # 该程序将处理相对于初始数据有一定偏移量 (offset) 的输入。
    # 例如：如果向量长度为 256，block_size 为 64，
    # 那么各个程序将分别访问 [0:64, 64:128, 128:192, 192:256] 范围内的元素。
    # 注意 offsets 实际上是一组指针偏移量数组：
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    # 创建掩码 (mask)，以防止显存越界访问 (Out-of-bounds)。
    mask = offsets < n_elements
    
    # 从 DRAM (全局显存) 中加载 x 和 y 的数据，
    # 当输入大小不是 BLOCK_SIZE 的整数倍时，掩码会屏蔽掉多余的元素。
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    
    # 将 x + y 的结果写回 DRAM。
    tl.store(output_ptr + offsets, output, mask=mask)


# %%
# 接下来声明一个辅助函数用于：
# (1) 预先分配输出张量 `z`
# (2) 以合适的网格/块大小 (Grid/Block size) 启动上述核函数：


def add(x: torch.Tensor, y: torch.Tensor):
    # 我们需要预先分配输出张量的显存。
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE
    n_elements = output.numel()
    
    BLOCK_SIZE = triton.next_power_of_2(n_elements)
 
    grid = lambda meta: (1, )

    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    
    # 我们返回 output 的句柄；但由于此时尚未调用 `torch.cuda.synchronize()`，
    # 核函数在这一刻仍然在 GPU 上异步运行。
    return output


# %%
# 现在我们可以使用上面的函数来计算两个 `torch.tensor` 对象的按元素加法，并验证其正确性：

torch.manual_seed(0)
size = 1023
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(f'PyTorch 与 Triton 计算结果的最大绝对误差为：'
      f'{torch.max(torch.abs(output_torch - output_triton))}')


import os

os.makedirs("./vecadd_dump2", exist_ok=True)

# 1. 触发一次 warmup 获取编译产物对象
compiled = add_kernel.warmup(x, y, output_triton, size, BLOCK_SIZE=triton.next_power_of_2(size), grid=(1,))

# 2. 将 PTX 汇编写入文件
with open("./vecadd_dump2/add_kernel.ptx", "w") as f:
    f.write(compiled.asm['ptx'])

# 3. 将 TTGIR (GPU IR) 写入文件
with open("./vecadd_dump2/add_kernel.ttgir", "w") as f:
    f.write(compiled.asm['ttgir'])

print("成功将 IR 文件导出至 ./vecadd_dump 目录！")