"""
低内存 Dropout
==============

在本教程中，你将编写一个内存高效的 Dropout 实现，其状态由单个 int32 类型的 seed（随机种子）组成。
这与传统的 Dropout 实现有所不同，传统实现的狀態通常是由与输入形状相同的位掩码（bit mask）张量组成。

通过本教程，你将了解：

* PyTorch 中 Dropout 朴素实现的局限性。

* Triton 中的并行伪随机数生成。

"""

# %%
# 基线实现 (Baseline)
# -------------------
#
# *dropout* 算子最早由 [SRIVASTAVA2014]_ 提出，作为一种在低数据场景下提升深度神经网络性能的方法（即正则化）。
#
# 它以一个向量作为输入，并产生一个形状相同的向量作为输出。输出中的每个标量都有 :math:`p` 的概率被置为零，
# 否则直接从输入复制。这迫使网络即使在只有 :math:`1 - p` 的输入标量可用时也能表现良好。
#
# 在评估（evaluation）阶段，我们希望发挥网络的全部威力，因此设置 :math:`p=0`。但直觉上，这会增加输出的范数
# （这通常是不好的，例如它可能导致输出 softmax 温度的人为下降）。为了防止这种情况，我们将输出乘以 :math:`\frac{1}{1 - p}`，
# 从而无论 dropout 概率如何，都能保持范数的一致性。
#
# 让我们首先看一个基线实现。

import tabulate
import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def _dropout(
    x_ptr,  # 输入指针
    x_keep_ptr,  # 0 和 1 掩码的指针
    output_ptr,  # 输出指针
    n_elements,  # `x` 张量中的元素数量
    p,  # `x` 的元素被置为零的概率
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # 加载数据
    x = tl.load(x_ptr + offsets, mask=mask)
    x_keep = tl.load(x_keep_ptr + offsets, mask=mask)
    # 下面这行是关键部分，正如上面段落中所描述的！
    output = tl.where(x_keep, x / (1 - p), 0.0)
    # 写回输出
    tl.store(output_ptr + offsets, output, mask=mask)


def dropout(x, x_keep, p):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    _dropout[grid](x, x_keep, output, n_elements, p, BLOCK_SIZE=1024)
    return output


# Input tensor
x = torch.randn(size=(10, ), device=DEVICE)
# Dropout mask
p = 0.5
x_keep = (torch.rand(size=(10, ), device=DEVICE) > p).to(torch.int32)
#
output = dropout(x, x_keep=x_keep, p=p)
print(tabulate.tabulate([
    ["input"] + x.tolist(),
    ["keep mask"] + x_keep.tolist(),
    ["output"] + output.tolist(),
]))

# %%
# 带种子的 Dropout (Seeded dropout)
# --------------------------------
#
# 上述 dropout 的实现工作得很好，但在处理时可能会有些繁琐。首先，我们需要存储 dropout 掩码用于反向传播。
# 其次，在使用重计算/检查点（recompute/checkpointing）时，dropout 状态管理可能会变得非常棘手
# （例如，参见 https://pytorch.org/docs/stable/checkpoint.html 中关于 `preserve_rng_state` 的所有说明）。
# 在本教程中，我们将介绍另一种实现，它：(1) 具有更小的内存占用；(2) 需要更少的数据搬移；
# 以及 (3) 简化了在多次调用 kernel 期间保持随机性的状态管理。
#
# Triton 中的伪随机数生成非常简单！在本教程中，我们将使用 :code:`triton.language.rand` 函数，
# 给定一个 seed 和一个 :code:`int32` 偏移量块，它会生成一个在 [0, 1) 范围内均匀分布的 :code:`float32` 值块。
# 但如果需要，Triton 还提供了其他 :ref:`随机数生成策略<Random Number Generation>`。
#
# .. note::
#   Triton 的 PRNG（伪随机数生成器）实现基于 Philox 算法（参见 [SALMON2011]_）。
#
# 让我们把它们组合在一起。


@triton.jit
def _seeded_dropout(
    x_ptr,
    output_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    # 计算由此实例处理的元素的内存偏移量
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # 从 x 加载数据
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # 随机修剪它
    random = tl.rand(seed, offsets)
    x_keep = random > p
    # 写回
    output = tl.where(x_keep, x / (1 - p), 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)


def seeded_dropout(x, p, seed):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    _seeded_dropout[grid](x, output, n_elements, p, seed, BLOCK_SIZE=1024)
    return output


x = torch.randn(size=(10, ), device=DEVICE)
# 与基线进行比较 - 从未实例化 dropout 掩码！
output = seeded_dropout(x, p=0.5, seed=123)
output2 = seeded_dropout(x, p=0.5, seed=123)
output3 = seeded_dropout(x, p=0.5, seed=512)

print(
    tabulate.tabulate([
        ["input"] + x.tolist(),
        ["output (seed = 123)"] + output.tolist(),
        ["output (seed = 123)"] + output2.tolist(),
        ["output (seed = 512)"] + output3.tolist(),
    ]))

# %%
# 瞧！只要种子相同，我们就会得到一个应用相同 dropout 掩码的 triton kernel！
# 如果你想进一步探索伪随机性在 GPU 编程中的应用，我们鼓励你
# 探索 `python/triton/language/random.py`！

# %%
# 练习
# ----
#
# 1. 扩展 kernel 以使其能够对矩阵进行操作，并使用一个种子向量——每行一个种子。
# 2. 添加对步长（striding）的支持。
# 3. (挑战) 实现一个用于稀疏约翰逊-林登斯特劳斯变换（sparse Johnson-Lindenstrauss transform）的 kernel，它每次都使用种子即时生成投影矩阵。

# %%
# 参考文献
# --------
#
# .. [SALMON2011] John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw, "Parallel Random Numbers: As Easy as 1, 2, 3", 2011
# .. [SRIVASTAVA2014] Nitish Srivastava and Geoffrey Hinton and Alex Krizhevsky and Ilya Sutskever and Ruslan Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", JMLR 2014