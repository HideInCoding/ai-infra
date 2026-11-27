"""
向量加法 (Vector Addition)
========================

在本教程中，你将使用 Triton 编写一个简单的向量加法 Kernel。

通过本教程，你将学习到：

* Triton 的基本编程模型。

* 用于定义 Triton Kernel 的 `triton.jit` 装饰器。

* 将自定义算子与原生参考实现（PyTorch）进行正确性校验和性能基准测试（Benchmark）的最佳实践。

"""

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
    
    # SPMD 发射网格表示并行运行的核函数实例数量。
    # 它类似于 CUDA 的 launch grid。可以是 Tuple[int]，也可以是 Callable(metaparameters) -> Tuple[int]。
    # 在这里，我们使用 1D 网格，网格的大小即为 Block 的数量：
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    
    # 注意：
    #  - 每个 torch.tensor 对象都会被隐式转换为指向其首元素的指针。
    #  - 被 `triton.jit` 装饰的函数可以通过传入发射网格 [] 来获取可调用的 GPU kernel。
    #  - 不要忘记以关键字参数的形式传递元参数 (meta-parameters，如 BLOCK_SIZE)。
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    
    # 我们返回 output 的句柄；但由于此时尚未调用 `torch.cuda.synchronize()`，
    # 核函数在这一刻仍然在 GPU 上异步运行。
    return output


# %%
# 现在我们可以使用上面的函数来计算两个 `torch.tensor` 对象的按元素加法，并验证其正确性：

torch.manual_seed(0)
size = 98432
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(f'PyTorch 与 Triton 计算结果的最大绝对误差为：'
      f'{torch.max(torch.abs(output_torch - output_triton))}')

# %%
# 看起来运行良好！

# %%
# 性能基准测试 (Benchmark)
# ---------------------
#
# 现在我们可以在不断增大的向量尺寸上测试自定义算子的性能，从而评估它相对于 PyTorch 原生实现的表现。
# 为了简化操作，Triton 提供了一套内置工具，允许我们非常简洁地绘制出不同问题规模下的自定义算子性能图表。


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # 用作图表 X 轴的参数名称。
        x_vals=[2**i for i in range(12, 28, 1)],  # `x_name` 参数对应的不同取值范围。
        x_log=True,  # X 轴采用对数坐标轴。
        line_arg='provider',  # 其不同取值对应图表中不同折线的参数名称。
        line_vals=['triton', 'torch'],  # `line_arg` 的可选值。
        line_names=['Triton', 'Torch'],  # 折线在图例中的显示名称。
        styles=[('blue', '-'), ('green', '-')],  # 折线的颜色和样式。
        ylabel='GB/s',  # Y 轴的标签名称。
        plot_name='vector-add-performance',  # 图表的名称（同时也用作保存图表的文件名）。
        args={},  # 未包含在 `x_names` 和 `y_name` 中的其他函数参数值。
    ))
def benchmark(size, provider):
    x = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y = torch.rand(size, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]  # 分位数 (中位数、20%分位数、80%分位数)
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles) # type: ignore
    elif provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles) # type: ignore
    
    # 显存吞吐带宽计算公式 (GB/s): 
    # (读取 x + 读取 y + 写入 output) * 元素字节数 / 耗时(秒)
    gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms) # type: ignore


# %%
# 我们现在可以运行上面被装饰的函数。
# 传入 `print_data=True` 查看性能数据，`show_plots=True` 绘制图形，
# 和/或传入 `save_path='/path/to/results/'` 将图表及原始 CSV 数据保存到磁盘：
import os
os.makedirs('vecadd_res', exist_ok=True)
benchmark.run(print_data=True, show_plots=True, save_path="vecadd_res")