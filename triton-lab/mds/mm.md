## 矩阵乘法 (Matrix Multiplication)

在本教程中, 你将编写一个非常短的高性能 FP16 矩阵乘法内核，其性能可与 cuBLAS 或 rocBLAS 媲美。

你将具体学习到：

* 块级（Block-level）矩阵乘法。
* 多维指针算术（Pointer Arithmetic）。
* 为提高 L2 缓存命中率而进行程序重排（Program re-ordering）。
* 自动性能调优。

## 动机 (Motivations)

矩阵乘法是大多数现代高性能计算系统的核心构件。

众所周知，它们极难优化，因此其实现通常由硬件厂商自己作为所谓的“内核库”（例如 cuBLAS）的一部分来完成。

不幸的是，这些库通常是专有的，无法轻易定制以适应现代深度学习工作负载的需求（例如融合激活函数）。

在本教程中，你将学习如何使用 Triton 自行实现高效的矩阵乘法，并且这种方式易于定制和扩展。

粗略地说，我们将编写的内核将实现以下分块算法，用于将一个 $(M, K)$ 矩阵乘以一个 $(K, N)$ 矩阵：

```python
# 并行执行
for m in range(0, M, BLOCK_SIZE_M):
  # 并行执行
  for n in range(0, N, BLOCK_SIZE_N):
    acc = zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=float32)
    for k in range(0, K, BLOCK_SIZE_K):
      a = A[m : m+BLOCK_SIZE_M, k : k+BLOCK_SIZE_K]
      b = B[k : k+BLOCK_SIZE_K, n : n+BLOCK_SIZE_N]
      acc += dot(a, b)
    C[m : m+BLOCK_SIZE_M, n : n+BLOCK_SIZE_N] = acc

```

其中双重嵌套 for 循环的每次迭代都由一个专用的 Triton 程序实例执行。

## 计算内核 (Compute Kernel)

事实上，上述算法在 Triton 中实现起来相当简单。

主要困难来自于计算在内循环中必须读取 $A$ 和 $B$ 块的内存位置。为此，我们需要多维指针算术。

## 指针算术 (Pointer Arithmetic)

对于行主序（row-major）2D 张量 $X$，$\text{X}[i, j]$ 的内存位置由 $\&\text{X}[i, j] = X + i \times \text{stride\_xi} + j \times \text{stride\_xj}$ 给出。

因此，$\text{A}[m : m+\text{BLOCK\_SIZE\_M}, k:k+\text{BLOCK\_SIZE\_K}]$ 和 $\text{B}[k : k+\text{BLOCK\_SIZE\_K}, n : n+\text{BLOCK\_SIZE\_N}]$ 的指针块可以用伪代码定义为：

```text
&A[m : m+BLOCK_SIZE_M, k:k+BLOCK_SIZE_K] =  a_ptr + (m : m+BLOCK_SIZE_M)[:, None]*A.stride(0) + (k : k+BLOCK_SIZE_K)[None, :]*A.stride(1);
&B[k : k+BLOCK_SIZE_K, n:n+BLOCK_SIZE_N] =  b_ptr + (k : k+BLOCK_SIZE_K)[:, None]*B.stride(0) + (n : n+BLOCK_SIZE_N)[None, :]*B.stride(1);

```

这意味着 A 和 B 块的指针可以在 Triton 中初始化（即 $k=0$），代码如下。另请注意，我们需要一个额外的取模运算来处理 $M$ 不是 $\text{BLOCK\_SIZE\_M}$ 的倍数或 $N$ 不是 $\text{BLOCK\_SIZE\_N}$ 的倍数的情况，在这种情况下，我们可以用一些无用的值填充数据，这些值不会对结果产生影响。对于 $K$ 维度，我们稍后将使用掩码加载（masking load）语义来处理。

```python
offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
offs_k = tl.arange(0, BLOCK_SIZE_K)
a_ptrs = a_ptr + (offs_am[:, None]*stride_am + offs_k [None, :]*stride_ak)
b_ptrs = b_ptr + (offs_k [:, None]*stride_bk + offs_bn[None, :]*stride_bn)

```

然后在内循环中按如下方式更新：

```python
a_ptrs += BLOCK_SIZE_K * stride_ak;
b_ptrs += BLOCK_SIZE_K * stride_bk;

```

## L2 缓存优化 (L2 Cache Optimizations)

如上所述，每个程序实例计算 $C$ 的一个 $[\text{BLOCK\_SIZE\_M}, \text{BLOCK\_SIZE\_N}]$ 块。

务必记住，计算这些块的顺序确实很重要，因为它会影响程序的 L2 缓存命中率，不幸的是，简单的行主序（row-major）排序：

```python
pid = tl.program_id(axis=0)
grid_n = tl.cdiv(N, BLOCK_SIZE_N)
pid_m = pid // grid_n
pid_n = pid % grid_n

```

这种方式是远远不够的。

一个可能的解决方案是以促进数据重用的顺序启动块。这可以通过在切换到下一列之前，将块按 $\text{GROUP\_M}$ 行一组进行“超级分组”（super-grouping）来完成：

```python
# 程序 ID
pid = tl.program_id(axis=0)
# M 轴上的程序 ID 数量
num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
# N 轴上的程序 ID 数量
num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
# 组中的程序数量
num_pid_in_group = GROUP_SIZE_M * num_pid_n
# 该程序所在的组 ID
group_id = pid // num_pid_in_group
# 组中第一个程序的行 ID
first_pid_m = group_id * GROUP_SIZE_M
# 如果 `num_pid_m` 不能被 `GROUP_SIZE_M` 整除，最后一组会更小
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
# *在组内*，程序按列主序排列
# *启动网格*中程序的行 ID
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
# *启动网格*中程序的列 ID
pid_n = (pid % num_pid_in_group) // group_size_m

```

例如，在下面的矩阵乘法中，每个矩阵的大小为 9 个块乘 9 个块，我们可以看到，如果我们按行主序计算输出，我们需要向 SRAM 中加载 90 个块来计算前 9 个输出块；但如果我们采用分组排序，我们只需要加载 54 个块。



## 代码解释

这段代码实现了 **块重排（Block Swizzling / Grouped Ordering）** 算法，用于将一维线性的程序 ID（`pid`）映射为二维矩阵乘法输出网格中的分块坐标（`pid_m` 和 `pid_n`）。它的核心目的是改变任务的执行顺序，从而显著提升 L2 缓存的命中率。

以下是对每一行代码的详细拆解：

* **`pid = tl.program_id(axis=0)`**
获取当前 Triton 内核实例在一维启动网格（Grid）中的全局线性 ID。
* **`num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)`**
计算输出矩阵 $C$ 在 $M$ 维度（行方向）上一共被切成了多少个块（`cdiv` 表示向上取整除法）。
* **`num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)`**
计算输出矩阵 $C$ 在 $N$ 维度（列方向）上一共被切成了多少个块。
* **`num_pid_in_group = GROUP_SIZE_M * num_pid_n`**
定义一个“超级组（Group）”包含的程序总数。每个组由固定行数 `GROUP_SIZE_M` 和 $N$ 方向上的所有列块（`num_pid_n`）共同组成。
* **`group_id = pid // num_pid_in_group`**
通过整除运算，计算当前的线性任务 `pid` 落在了哪一个“组”里。
* **`first_pid_m = group_id * GROUP_SIZE_M`**
计算当前组在整个 $M$ 维度上的起始块行号。
* **`group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)`**
处理边界条件。如果总行数不能被 `GROUP_SIZE_M` 整除，最后一组的实际行数会小于设定的 `GROUP_SIZE_M`，这里取两者的最小值以防越界。
* **`pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)`**
计算当前块在 $M$ 维度上的具体坐标。它先通过求余定位到组内的偏移，再结合组大小计算出实际的全局行块索引。
* **`pid_n = (pid % num_pid_in_group) // group_size_m`**
计算当前块在 $N$ 维度上的具体坐标。这行代码与上一行共同实现了在组内采用列主序（Column-Major）遍历。

### 为什么这样写？

传统的行主序会导致计算完一行后，缓存的数据全部失效。而通过这种分组算法，任务在局部区域内成块地盘旋（先在纵向小范围内密集计算，充分复用同一片 $A$ 矩阵或 $B$ 矩阵的数据），从而把原本频繁发生的高昂全局内存（DRAM）访问转化为高速的 L2 缓存命中。


## 模拟运行

设定网格参数与前图完全一致：

* **$M$ 方向总块数**：`num_pid_m = 9`
* **$N$ 方向总块数**：`num_pid_n = 9`
* **组高度**：`GROUP_SIZE_M = 3`

由此可得每组包含的总任务数：


$$\text{num\_pid\_in\_group} = \text{GROUP\_SIZE\_M} \times \text{num\_pid\_n} = 3 \times 9 = 27$$

代入 `pid = 0` 到 `8`（即刚好对应刚才那张图中左上角 $3 \times 3$ 区域的前 9 个任务）进行模拟：

---

### 1. 基础参数计算 (`pid` 属于第 0 组)

* `group_id = pid // 27 = 0`
* `first_pid_m = 0 * 3 = 0`
* `group_size_m = min(9 - 0, 3) = 3`

核心映射公式简化为：

* `pid_m = (pid % 27) % 3`
* `pid_n = (pid % 27) // 3`

---

### 2. 逐个 `pid` 模拟

* **`pid = 0`**
* `pid_m = 0 % 3 = 0`
* `pid_n = 0 // 3 = 0`
* **坐标**：`(0, 0)`


* **`pid = 1`**
* `pid_m = 1 % 3 = 1`
* `pid_n = 1 // 3 = 0`
* **坐标**：`(1, 0)`


* **`pid = 2`**
* `pid_m = 2 % 3 = 2`
* `pid_n = 2 // 3 = 0`
* **坐标**：`(2, 0)`
*(至此，第 0 列的 3 个纵向块填满)*


* **`pid = 3`**
* `pid_m = 3 % 3 = 0`
* `pid_n = 3 // 3 = 1`
* **坐标**：`(0, 1)`


* **`pid = 4`**
* `pid_m = 4 % 3 = 1`
* `pid_n = 4 // 3 = 1`
* **坐标**：`(1, 1)`


* **`pid = 5`**
* `pid_m = 5 % 3 = 2`
* `pid_n = 5 // 3 = 1`
* **坐标**：`(2, 1)`
*(至此，第 1 列的 3 个纵向块填满)*


* **`pid = 6`**
* `pid_m = 6 % 3 = 0`
* `pid_n = 6 // 3 = 2`
* **坐标**：`(0, 2)`


* **`pid = 7`**
* `pid_m = 7 % 3 = 1`
* `pid_n = 7 // 3 = 2`
* **坐标**：`(1, 2)`


* **`pid = 8`**
* `pid_m = 8 % 3 = 2`
* `pid_n = 8 // 3 = 2`
* **坐标**：`(2, 2)`
*(至此，第 2 列的 3 个纵向块填满)*



---

### 与图示的对应关系

通过上述模拟可以完美印证前一张图中的矩阵 $C$ 标注：

* **第 0 列**依次计算：`0` $\to$ `1` $\to$ `2`（纵向向下）
* **第 1 列**依次计算：`3` $\to$ `4` $\to$ `5`（纵向向下）
* **第 2 列**依次计算：`6` $\to$ `7` $\to$ `8`（纵向向下）

当把这个 $3 \times 3$ 的局部方块算完后（即 `pid` 到了 26 之前），才会整体平移到下一组（即 $M$ 方向的下 3 行），从而完美实现 L2 缓存的数据复用。



## 所以它还是依赖一个假设？如果两个Program(block)的索引解决，那么它们的执行时间也比较接近？

是的，你的理解非常到位！这里确实包含了一个底层假设：**“网格空间索引相近 $\approx$ 硬件调度时间相近”**。

这个假设之所以能够成立并发挥巨大威力，是由 GPU 的硬件架构和调度机制决定的。主要基于以下几个硬件层面的事实：

### 1. 硬件调度器的顺序分发机制 (In-order/Sequential Dispatch)

GPU 的硬件 Block 调度器（位于 GPC 层面）在把任务分发给各个 SM 时，绝不是完全随机盲选的。对于一维的 `pid` 序列，调度器在很大程度上是**按顺序或按批次**（Sequential/Batching）从任务队列中提取任务并塞给空闲的 SM 的。因此，索引相邻的块（比如 `pid = 5` 和 `pid = 6`）在时间上大概率会一起或前后脚被派发出去。

### 2. “并发波次” (Waves) 的概念

GPU 的计算资源（SM 数量和寄存器/SRAM 大小）是有限的。如果一共有 81 个 Block，但你的 GPU 同时只能容纳 27 个 Block 在跑，那么这 81 个任务就会被分成 **3 个 Wave（波次）** 执行：

* **第 1 波：** `pid` 0 到 26
* **第 2 波：** `pid` 27 到 53
* **第 3 波：** `pid` 54 到 80

分组排序（Swizzling）的核心意义，正是**通过精巧的数学映射，把那些需要访问相同 $A$ 矩阵条带的 Block，强行挤压在同一个 Wave 或相邻的 Wave 里**。只要它们掉进了同一个 Wave 或紧邻的波次，它们在时间上就是高度重叠、前后脚执行的。

### 3. L2 缓存的“生存时间窗口” (Lifetime Window)

缓存命中并不要求两个程序做到绝对的“微秒级同步”。
只要第一个 Program 把数据加载到 L2 缓存后，第二个（索引相近的）Program 在 **L2 缓存还没把这部分数据淘汰（Evict）的黄金时间窗口内**发起访存请求，就能直接命中缓存。因为相邻索引的 Program 被调度的概率在时间上靠得足够近，这个窗口期完全能够被满足。

这种优化本质上是一种**基于概率与硬件特性的“软硬协同”**：它不依赖严格的软件锁或同步原语（GPU 跨 Block 同步代价极大），而是利用 GPU 硬件调度器的批次分发规律，在统计学上最大化了 L2 缓存的复用率。



## 为什么offs_am要用None在第二个维度增加。而offs_k的None在第一个位置。用一个具体的数值例子说明


这是利用了 NumPy / Triton 的广播机制（Broadcasting）来生成一个 **二维的网格坐标（2D Grid Offset）**。

这样做的目的是把两个一维的向量（行偏移和列偏移）组合成一个二维矩阵，从而一次性计算出整个 $BLOCK\_SIZE\_M \times BLOCK\_SIZE\_K$ 矩阵块中**每一个元素**在内存中的绝对地址。

我们可以用一个具体的数值例子来推导。

### 设定数值例子

假设：

* `BLOCK_SIZE_M = 4`（行块大小为 4）
* `BLOCK_SIZE_K = 2`（列/内循环块大小为 2）
* `stride_am = 10`（矩阵 A 的行步幅，即每前进一行，内存地址加 10）
* `stride_ak = 1`（矩阵 A 的列步幅，即每前进一列，内存地址加 1）

---

### 第一步：原始的一维偏移向量

假设当前计算的是第 0 个块（`pid_m = 0`），忽略基地址 `a_ptr`：

* `offs_am` 的原始值（形状为 `(4,)`）：`[0, 1, 2, 3]`
* `offs_k` 的原始值（形状为 `(2,)`）：`[0, 1]`

---

### 第二步：增加 `None`（即 `np.newaxis`）改变形状

* `offs_am[:, None]` 将其从一维变为**列向量**（形状从 `(4,)` 变为 `(4, 1)`）：

$$\begin{bmatrix} 0 \\ 1 \\ 2 \\ 3 \end{bmatrix}$$


* `offs_k[None, :]` 将其从一维变为**行向量**（形状从 `(2,)` 变为 `(1, 2)`）：

$$\begin{bmatrix} 0 & 1 \end{bmatrix}$$



---

### 第三步：乘以步幅并相加（触发广播机制）

计算表达式：`offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak`

1. **计算行偏移部分：**

$$\begin{bmatrix} 0 \\ 1 \\ 2 \\ 3 \end{bmatrix} \times 10 = \begin{bmatrix} 0 \\ 10 \\ 20 \\ 30 \end{bmatrix} \quad \text{(形状为 } 4 \times 1 \text{)}$$


2. **计算列偏移部分：**

$$\begin{bmatrix} 0 & 1 \end{bmatrix} \times 1 = \begin{bmatrix} 0 & 1 \end{bmatrix} \quad \text{(形状为 } 1 \times 2 \text{)}$$


3. **矩阵广播相加：**
一个 $(4, 1)$ 的矩阵和一个 $(1, 2)$ 的矩阵相加，通过广播机制会扩展成一个 **$4 \times 2$ 的二维矩阵**：

$$\begin{bmatrix}     0 \\ 10 \\ 20 \\ 30     \end{bmatrix}     +     \begin{bmatrix}     0 & 1     \end{bmatrix}    =    \begin{bmatrix}     0+0 & 0+1 \\     10+0 & 10+1 \\     20+0 & 20+1 \\     30+0 & 30+1     \end{bmatrix}    =    \begin{bmatrix}     0 & 1 \\     10 & 11 \\     20 & 21 \\     30 & 31     \end{bmatrix}$$



---

### 结果的含义

最终得到的这个 $4 \times 2$ 的二维矩阵，就是该 BLOCK 中所有 8 个元素对应的**相对内存偏移量**：

* 第 0 行第 0 列的元素偏移是 `0`
* 第 1 行第 1 列的元素偏移是 `11`（即 $1 \times 10 + 1 \times 1$）
* 第 3 行第 0 列的元素偏移是 `30`（即 $3 \times 10 + 0 \times 1$）

### 为什么必须这样写？

* 如果**都不加** `None`，形状分别是 `(4,)` 和 `(2,)`，无法直接相加（维度不匹配）。
* 如果把 `None` 写反（例如 `offs_am[None, :]` 和 `offs_k[:, None]`），它们的维度组合起来就会变成矩阵转置后的形状，导致行和列的索引错位，从 SRAM 读取矩阵数据时就会发生灾难性的内存错乱。
* 这种写法（列向量 + 行向量）是 GPU 编程中利用广播机制高效生成 **2D 内存寻址网格（Index Grid）** 的标准范式。



## autotune

这段代码展示了 Triton 中最核心的性能优化利器之一：**自动调优（Autotuning）**。

在编写 GPU 内核时，诸如 `BLOCK_SIZE_M`、`num_warps`、`num_stages` 等参数对性能有着决定性的影响，但它们最优的具体数值往往取决于矩阵的实际尺寸（$M, N, K$）以及运行的硬件型号（NVIDIA CUDA 还是 AMD HIP）。`triton.autotune` 的作用就是**在运行时自动尝试多组配置，并挑选出执行速度最快的那一组**。

代码中与 `triton.autotune` 相关的核心逻辑可以拆解为以下几个部分：

### 1. 配置生成器（`get_cuda_autotune_config` / `get_hip_autotune_config`）

这两函数负责提供一个由 `triton.Config` 组成的列表，也就是**候选配置菜单**。每个 `triton.Config` 包含两类参数：

* **元参数（Meta-parameters）：** 如 `BLOCK_SIZE_M`、`BLOCK_SIZE_N`、`BLOCK_SIZE_K` 和 `GROUP_SIZE_M`。它们会作为常量传给 Triton 内核，直接决定每个线程块（Thread Block）切分矩阵的大小。
* **编译选项（Compiler Options）：**
* `num_warps`：每个线程块分配多少个 Warp（一个 Warp 通常包含 32 个线程）。例如 `num_warps=8` 意味着一个 Block 有 256 个线程协同工作。
* `num_stages`：软件流水线级数（Software Pipelining）。级数越高，编译器越能通过异步预取隐藏全局内存（DRAM）的访问延迟。



### 2. 硬件分支选择（`get_autotune_config`）

通过 `is_cuda()` 判断当前硬件环境：

* 如果是 NVIDIA 显卡，返回针对 CUDA 架构精心调优的一系列配置（其中前几组适合常规 FP16，后几组带有更大的 `BLOCK_SIZE_K=128`，更适合低精度 FP8 计算）。
* 如果是 AMD 显卡（HIP），则返回适配 AMD CDNA 架构的配置，并额外通过字典合并运算符 `s | {'matrix_instr_nonkdim': 16}` 传入矩阵核心指令相关的参数。

### 3. `@triton.autotune` 装饰器的参数含义

装饰器修饰在 `matmul_kernel` 上，主要接收两个关键参数：

* **`configs`：** 传入上面准备好的候选配置列表。Triton 在初次遇到特定尺寸的矩阵运算时，会把列表里的每一个配置都在硬件上实际编译并跑一遍（Benchmark）。
* **`key=['M', 'N', 'K']`：** **这是自动调优的键（Key）**。
* **它的工作原理：** Triton 会根据矩阵的维度 $M, N, K$ 的数值来作为缓存键。如果下一次再调用该矩阵乘法，且 $M, N, K$ 的值没有变，Triton 就直接使用上一次测出来的“最优配置”，而不需要重新耗时测试。如果 $M, N, K$ 变了（比如输入变成了另一种尺寸），它才会触发新一轮的自动调优测量。



### 总结

通过 `@triton.autotune`，开发者无需手动去盲目猜测或硬编码哪种块大小（Block Size）性能最好，框架会在幕后进行穷举测试，从而让同一个内核在不同的输入规模和硬件平台上都能自动适配并达到接近手写极致优化的巅峰性能。



## 对比一下triton的group优化和cuda里用shared memory优化的tiled 矩阵乘法，它们有什么相同点和不同点

Triton 的 **Group 优化（块分组排序 / Block Swizzling）** 与 CUDA 传统手写中基于 **Shared Memory（共享内存）的 Tiled（分块）矩阵乘法**是 GPU 高性能计算中两项核心但维度的优化技术。

它们虽然都是为了解决矩阵乘法中**全局内存（DRAM）带宽瓶颈**，但优化的**层级**和**侧重点**截然不同。

---

### 一、 相同点

1. **核心目标一致：** 两者的最终目的都是**减少对慢速全局内存（DRAM）的重复访问**，通过提高数据重用率来压榨 GPU 的极限算力。
2. **分块思想一致：** 都将宏大的全局矩阵运算（$M \times N \times K$）拆解为多个微小的 Block 级别（如 `BLOCK_SIZE_M`, `BLOCK_SIZE_N`）的子矩阵运算。

---

### 二、 不同点

| 比较维度 | Triton 的 Group 优化 (Block Swizzling) | CUDA 的 Shared Memory Tiled 矩阵乘法 |
| --- | --- | --- |
| **优化层级 (Level)** | **Grid / 任务调度层**（宏观层面）改变的是**不同 Thread Block 之间的执行顺序与映射关系**。 | **Thread Block / 微架构层**（微观层面）改变的是**单个 Thread Block 内部线程如何协同搬运和计算数据**。 |
| **目标缓存 (Target Cache)** | 针对的是 **Global L2 Cache**。通过调整任务顺序，让跨 Block 之间需要相同数据的任务在时间上靠近，从而提高**全局 L2 缓存命中率**。 | 针对的是 **L1 Cache / Shared Memory (SRAM)**。让同一个 Block 内的多个线程通过显式的共享内存，反复复用加载到片上的数据。 |
| **实现复杂度** | **极低**。只需要在计算网格索引（Grid Index）时，套用一段数学映射公式（把行主序改为分组蛇形/列主序）。 | **极高**。需要手动声明 `__shared__` 内存、编写线程协同加载逻辑、处理边界对齐、使用 `__syncthreads()` 同步栅栏。 |
| **Triton 中的角色** | Triton 用户需要显式或隐式地通过代码或配置指定 `GROUP_SIZE_M`。 | 在 Triton 中，**Shared Memory Tiling 是由 Triton 编译器在底层自动完成的**。用户只需写逻辑上的 `tl.dot(a, b)`，编译器会自动帮你把数据加载到 SRAM/寄存器中。 |

---

### 三、 深度剖析：它们是如何配合的？

在现代高效的矩阵乘法（如 cuBLAS 或 Triton 生成的内核）中，**这两者其实是黄金搭档，并不冲突：**

1. **微观上（CUDA Tiled / Triton 底层）：**
当一个 Thread Block 被分配到某个 SM 上后，它内部的线程会利用 **Shared Memory** 把 $A$ 和 $B$ 的小块（Tile）从 DRAM 抓到芯片高速缓存中，做流水线乘加（Micro-kernel GEMM）。这一步解决了**单个任务内部**的访存延迟。
2. **宏观上（Triton Group 优化）：**
整个矩阵有成百上千个这样的 Thread Block。如果让它们盲目地按行主序乱跑，刚刚被某个 Block 读到 **L2 缓存**里的 $A$ 矩阵横条，很快就会被其他无关的 Block 挤掉。而 **Group 优化** 强行规定了一套“分群蛇形遍历”的顺序，确保在宏观调度上，吃同一锅饭（访问相同 $A$ 或 $B$ 区域）的 Block 能够**成群结队、前脚后脚地被 GPU 调度执行**，最大化 L2 缓存的存活寿命。

### 总结

* CUDA 的 Tiled 优化解决的是 **“怎么在一个 Block 内部高效榨干片上 SRAM”**。
* Triton 的 Group 优化解决的是 **“怎么在整个 GPU 级别让不同 Block 更有默契、不浪费全局 L2 缓存”**。


## 那triton的group(program)内，线程会利用shared memory吗？

**会，而且这是 Triton 高效的核心所在。**

在一个 Triton 的 program（在硬件上对应一个 **CUDA Thread Block / CTA**）内部，线程会**大量使用 GPU 的片上 SRAM（Shared Memory）和寄存器**。

但它与手写 CUDA 的方式有着本质的区别：

### 1. 谁来管理 Shared Memory？

* **手写 CUDA：** 程序员必须显式地在代码中写出 `__shared__ float smem[...]`，手动计算每个线程该把数据搬到共享内存的哪个位置，并且极其小心地插入 `__syncthreads()` 同步栅栏，防止数据还没搬完就被读取。
* **Triton 编程：** 你在 Python 代码里**看不到任何显式的 `__shared__` 或 `__syncthreads()**`。因为**这些繁琐的 Shared Memory 分配、多级流水线缓存、异步数据搬运和线程同步，全部由 Triton 编译器（基于 MLIR）在底层自动搞定了**。

### 2. 编译器在底层是如何利用 Shared Memory 的？

当你写下以下代码时：

```python
accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    a = tl.load(a_ptrs, ...)
    b = tl.load(b_ptrs, ...)
    accumulator = tl.dot(a, b, accumulator)
    # 推进指针...

```

Triton 编译器在把它翻译成 PTX / SASS 机器码时，会自动执行以下优化：

1. **自动 Tiling 与 SRAM 缓存：** 编译器会把 `a` 和 `b` 的数据块先从全局内存（DRAM）加载到 **Shared Memory（SRAM）** 中。
2. **硬件张量核心（Tensor Cores）映射：** 编译器会自动把 `tl.dot` 编译为硬件的矩阵乘指令（如 NVIDIA 的 `mma.sync` 或 `wgmma`），让 Block 内的各个 Warp 协同配合，直接从 Shared Memory 或寄存器中高效读写数据。
3. **软件流水线（Software Pipelining）：** 还记得配置里的 `num_stages=4` 吗？这就是在告诉编译器：**“请在 Shared Memory 里给我开辟 4 级流水线缓冲区”**。这样当计算单元正在算第 $k$ 块时，硬件可以同时在后台用异步指令（如 `cp.async`）把第 $k+1$ 块从 DRAM 预取到 Shared Memory 里，彻底掩盖访存延迟。

### 总结

一个 Triton 的 Program 内部，**完全是在利用 Shared Memory 和寄存器进行类似手写 CUDA 的高性能 Tiled 计算的**，只不过这一切由**编译器自动代劳**了。

因此：

* **Program 内部**：依赖编译器自动分配和调度 **Shared Memory (SRAM)**，解决单个计算块内部的带宽和计算效率问题。
* **Group 优化（Swizzling）**：在宏观网格调度层面，解决多个 Program 之间对 **Global L2 Cache** 的争夺与复用问题。

这两者结合，正是 Triton 既能保持 Python 级开发的高易用性，又能达到甚至逼近手写 CUDA 极致性能的原因。


## 为什么计算offs_am和offs_bn时要求模

求模操作（`% M` 和 `% N`）的存在是为了**安全地处理矩阵边界（Edge Blocks）**，防止当矩阵维度无法被块大小整除时发生越界访问。

### 为什么需要 `% M` 和 `% N`？

当矩阵的行数 $M$ 或列数 $N$ 不是 `BLOCK_SIZE` 的整数倍时，网格边缘的最后一个 Block 会超出矩阵的实际物理边界。如果没有求模运算，计算出的内存指针就会指向未分配的非法内存区，直接导致 GPU 内核崩溃（Illegal Memory Access）。

### 具体的数值例子说明

假设：

* 矩阵的实际行数 $M = 10$（即合法的行索引是 `0` 到 `9`）
* 块大小 `BLOCK_SIZE_M = 4`
* 共有 $\lceil 10 / 4 \rceil = 3$ 个块 (`pid_m = 0, 1, 2`)

当程序运行到**最后一个边缘块**时：

* `pid_m = 2`
* 基础偏移计算：`pid_m * BLOCK_SIZE_M = 2 * 4 = 8`
* `tl.arange(0, 4)` 生成的局部偏移是：`[0, 1, 2, 3]`

#### 1. 如果没有 `% M`：

直接相加得到的行索引为：


$$8 + [0, 1, 2, 3] = [8, 9, \mathbf{10}, \mathbf{11}]$$

* 索引 `8` 和 `9` 是合法的。
* 索引 **`10`** 和 **`11`** 已经超出了矩阵的最大行数 $10$。
* 指针 `a_ptrs` 会指向矩阵外面的未知内存。当执行 `tl.load()` 时，轻则读到垃圾数据导致计算结果错误，重则触发硬件异常，抛出 `CUDA error: an illegal memory access was encountered` 并导致程序崩溃。

#### 2. 如果加上 `% M`（即 `% 10`）：

运算过程变为：


$$([8, 9, 10, 11]) \pmod{10} = [8, 9, \mathbf{0}, \mathbf{1}]$$

* 超出边界的索引 `10` 和 `11` 被**安全地“折返”回了矩阵头部**（变成了行 `0` 和行 `1`）。
* 这样一来，所有生成的指针地址都严格落在合法的内存分配范围内 `[0, 9]` 之间，彻底避免了硬件级别的越界崩溃。

### 为什么“折返”到头部不会污染计算结果？

你可能会好奇：把越界的索引折返到 0 和 1 行，不会把头部的数据重复加进计算里吗？
在 Triton 的这个经典实现中，边缘块多出来的无效计算最终会通过后续的掩码（Mask）或写回控制被安全过滤，或者利用合法的虚拟寻址保证物理内存不发生 Fault。这种 `% M` 的取模对齐技巧是 GPU 编程中兼顾性能与安全、避免分支判断（Branch Divergence）的标准泛化手段。


## Demo

所以列是通过Mask来补0，而行是通过折返来防止越界，然后通过输出的mask(c)丢弃无用(无效)的结果。当然行也可以通过Mask来补0，但是效率较低。


注意：a的列当然只能补0，不能折返，否则结果就是错误的。而对于a的行是b的列，虽然折返返回的结果不对，但是因为我们是用a的行乘以b的列，虽然b的列越界的部分值不对，但是因为这部分对应的a的值都是0了，所以最终结果没有问题。


```cpp
#cuda
#define BLOCK_M 16
#define BLOCK_N 16
#define BLOCK_K 16

__global__ void matmul_wrapped_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_bk, int stride_bn,
    int stride_cm, int stride_cn
) {
    // 计算当前线程负责的全局行与列
    int row = blockIdx.y * BLOCK_M + threadIdx.y;
    int col = blockIdx.x * BLOCK_N + threadIdx.x;

    // 1. 【行方向防越界】：对 A 的行索引进行求模折返（Wrap around）
    // 确保物理指针寻址绝对不越界，对应 Triton 中的 offs_am % M
    int wrapped_row = row % M;

    float accumulator = 0.0f;

    // 2. 【沿 K 维度循环计算】
    for (int k = 0; k < K; k += BLOCK_K) {
        // 当前线程在 K 维度的坐标
        int k_idx = k + threadIdx.x; // 简化示例：假设 BLOCK_M == BLOCK_K

        // 【列/K维 Mask 补0逻辑】：
        // 如果 K 维度越界，则对应的数据视为 0，不参与有效累加
        float a_val = 0.0f;
        if (k_idx < K) {
            a_val = A[wrapped_row * stride_am + k_idx * stride_ak];
        }

        // B 的加载同样需要考虑列或 K 维度的边界
        int b_row = k + threadIdx.y; // 对应 B 的行
        float b_val = 0.0f;
        if (b_row < K && col < N) {
            b_val = B[b_row * stride_bk + col * stride_bn];
        }

        accumulator += a_val * b_val;
    }

    // 3. 【输出端拦截（c_mask）】：
    // 只有当真实的全局行和列都没有超出矩阵大小时，才将结果写回 C 矩阵
    // 这会无情丢弃因行折返（wrapped_row）带来的无效计算垃圾结果
    if (row < M && col < N) {
        C[row * stride_cm + col * stride_cn] = accumulator;
    }
}

```

### 核心逻辑映射说明

1. **行折返（`wrapped_row = row % M`）**：在 CUDA 中同样可以通过取模让越界的线程指针合法化，避免触发硬件级的 `Illegal Memory Access` 异常。
2. **K 维度 Mask 补 0（`if (k_idx < K)`）**：在内循环加载数据时，对越界的 $K$ 坐标赋予 `0.0f`，保证数学乘加结果的正确性。
3. **输出拦截（`if (row < M && col < N)`）**：在最后写入全局内存前进行双向边界检查，把边缘多余线程由于行折返算出来的“错题”彻底丢弃，不污染最终输出。


$$\tilde{A}_{i,j} =  \begin{cases}  A_{(i \pmod M), j}, & \text{if } j < K \\  0, & \text{if } j \ge K  \end{cases} \quad \text{for } 0 \le i < \text{BLOCK\_SIZE\_M}, \, 0 \le j < \text{BLOCK\_SIZE\_K}$$

其中，当 $M=3, K=3$ 且 $\text{BLOCK\_SIZE\_M} = 4, \text{BLOCK\_SIZE\_K} = 4$ 时：

* 行方向（$i$ 维度）通过求模折返：当 $i = 3$ 时，$3 \pmod 3 = 0$，因此第 3 行复用了第 0 行的数据 `[1, 2, 3]`。
* 列方向（$j$ 维度）通过掩码补零：当 $j = 3 \ge K$ 时，超出的部分补 `0`。

最终参与分块矩阵乘法的扩展后矩阵表达式为：

$$\begin{bmatrix} A_{0,0} & A_{0,1} & A_{0,2} & 0 \\ A_{1,0} & A_{1,1} & A_{1,2} & 0 \\ A_{2,0} & A_{2,1} & A_{2,2} & 0 \\ A_{0,0} & A_{0,1} & A_{0,2} & 0  \end{bmatrix} \times \begin{bmatrix} B_{0,0} & B_{0,1} \\ B_{1,0} & B_{1,1} \\ B_{2,0} & B_{2,1} \\ 0       & 0        \end{bmatrix} = \begin{bmatrix} 1 & 2 & 3 & 0 \\ 4 & 5 & 6 & 0 \\ 7 & 8 & 9 & 0 \\ 1 & 2 & 3 & 0  \end{bmatrix} \times \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \\ 0 & 0  \end{bmatrix}$$

计算扩展后的矩阵乘法：

$$\tilde{C} = \begin{bmatrix}  1 & 2 & 3 & 0 \\  4 & 5 & 6 & 0 \\  7 & 8 & 9 & 0 \\  1 & 2 & 3 & 0  \end{bmatrix} \times \begin{bmatrix}  1 & 2 \\  3 & 4 \\  5 & 6 \\  0 & 0  \end{bmatrix}$$

逐行计算结果：

* **第 0 行**（对应真实矩阵第 0 行）：
* $\tilde{C}_{0,0} = (1\times1) + (2\times3) + (3\times5) + (0\times0) = 1 + 6 + 15 + 0 = 22$
* $\tilde{C}_{0,1} = (1\times2) + (2\times4) + (3\times6) + (0\times0) = 2 + 8 + 18 + 0 = 28$


* **第 1 行**（对应真实矩阵第 1 行）：
* $\tilde{C}_{1,0} = (4\times1) + (5\times3) + (6\times5) + (0\times0) = 4 + 15 + 30 + 0 = 49$
* $\tilde{C}_{1,1} = (4\times2) + (5\times4) + (6\times6) + (0\times0) = 8 + 20 + 36 + 0 = 64$


* **第 2 行**（对应真实矩阵第 2 行）：
* $\tilde{C}_{2,0} = (7\times1) + (8\times3) + (9\times5) + (0\times0) = 7 + 24 + 45 + 0 = 76$
* $\tilde{C}_{2,1} = (7\times2) + (8\times4) + (9\times6) + (0\times0) = 14 + 32 + 54 + 0 = 100$


* **第 3 行**（由第 0 行折返出来的“垃圾行”）：
* $\tilde{C}_{3,0} = (1\times1) + (2\times3) + (3\times5) + (0\times0) = 22$
* $\tilde{C}_{3,1} = (1\times2) + (2\times4) + (3\times6) + (0\times0) = 28$



最终算出的 $\tilde{C}$ 矩阵为：


$$\tilde{C} = \begin{bmatrix}  22 & 28 \\  49 & 64 \\  76 & 100 \\  22 & 28  \end{bmatrix}$$

### 验证结论

1. **有效区域（前 3 行）**：计算出的结果 $\begin{bmatrix} 22 & 28 \\ 49 & 64 \\ 76 & 100 \end{bmatrix}$ 与真实的 $A \times B$ 完全一致（因为多出来的列乘以 `0` 被抵消了）。
2. **多余区域（第 4 行）**：算出来的 `[22, 28]` 是由于行折返带来的垃圾数据，但在写回显存时，由于 `c_mask` 限制了行索引必须小于 $3$，这一行会被直接丢弃，最终保存在显存里的结果完全正确。

## Triton的Mask

在 Triton 里，**`mask` 的底层机制绝不是“先暴力读取、再过滤”**（如果真是先读后滤，那确实会像你说的引发越界崩溃）。

它的实际行为在底层和 CUDA 的 `if` 控制（条件分支）有异曲同工之妙，但在编译期和硬件指令层有更优雅的实现。

### 1. Triton 的 `mask` 到底是怎么工作的？

当你在 Triton 中写下：

```python
x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

```

Triton 编译器（基于 MLIR）并不会傻乎乎地生成一条无视边界、强行把野指针数据读进来的指令。相反，它会做以下两件事：

1. **谓词保护（Predication / Guarding）：**
在生成的底层 PTX / SASS 机器码中，带有 `mask` 的加载指令会被翻译为带有**谓词寄存器（Predicated Instructions）**的访存指令（类似于 CUDA 中的条件谓词控制）。如果某个线程对应的 `mask` 为 `false`，硬件层面的执行单元会直接**跳过该地址的物理 DRAM 读写事务（Transaction）**。
2. **绝对安全：**
因为硬件层面被谓词拦截了，所以**根本不会发生非法的物理内存访问**，自然也就不会触发硬件级的 `Illegal Memory Access` 异常。

### 2. 它和 CUDA 里的 `if` 控制是一样的吗？

* **逻辑效果完全一样：** 它们的目的都是“确保越界线程不发起真实的访存”。
* **代码形态与效率不同：**
* **在传统 CUDA 中：** 如果用 `if (idx < n)` 来控制，写不好可能会导致同一个 Warp 内部出现**分支分化（Branch Divergence）**，影响执行效率。
* **在 Triton 中：** 统一的 `mask` 抽象允许编译器和 GPU 硬件通过**向量化谓词指令**来处理，既没有显式写 `if` 带来的分支麻烦，又能享受硬件级谓词屏蔽带来的安全性。



### 3. 为什么前面还要强调 `% M` 的风险？

既然 `mask` 这么安全，为什么前面矩阵乘法还要用 `% M` 呢？
因为在二维指针批量计算（Pointer Arithmetic）中，如果基础地址偏移（Base Offset）本身由于计算公式超出了整个大矩阵分配的地址范围，某些老旧的硬件驱动或底层的指针安全静态分析器，在编译阶段可能会对“纯粹越界的指针表达式”产生警惕。

但对于**带有 `mask` 的 `tl.load` 和 `tl.store` 自身**而言，它们的读取动作是绝对受到 `mask` 严格保护的，**绝不会发生“先盲目读取再过滤”的风险**。