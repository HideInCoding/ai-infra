## backward

```python
    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        assert do.is_contiguous()
        assert q.stride() == k.stride() == v.stride() == o.stride() == do.stride()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH, N_HEAD, N_CTX = q.shape[:3]
        PRE_BLOCK = 128
        NUM_WARPS, NUM_STAGES = 4, 5
        BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
        BLK_SLICE_FACTOR = 2
        RCP_LN2 = 1.4426950408889634  # = 1.0 / ln(2)
        arg_k = k
        arg_k = arg_k * (ctx.sm_scale * RCP_LN2)
        PRE_BLOCK = 128
        assert N_CTX % PRE_BLOCK == 0
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        delta = torch.empty_like(M)
        _attn_bwd_preprocess[pre_grid](
            o, do,  #
            delta,  #
            BATCH, N_HEAD, N_CTX,  #
            BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM  #
        )
        grid = (N_CTX // BLOCK_N1, 1, BATCH * N_HEAD)
        _attn_bwd[grid](
            q, arg_k, v, ctx.sm_scale, do, dq, dk, dv,  #
            M, delta,  #
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),  #
            N_HEAD, N_CTX,  #
            BLOCK_M1=BLOCK_M1, BLOCK_N1=BLOCK_N1,  #
            BLOCK_M2=BLOCK_M2, BLOCK_N2=BLOCK_N2,  #
            BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,  #
            HEAD_DIM=ctx.HEAD_DIM,  #
            num_warps=NUM_WARPS,  #
            num_stages=NUM_STAGES,  #
            CAUSAL=ctx.causal,  #
        )

        return dq, dk, dv, None, None, None, None
```

这段代码是一个基于 **Triton**（或 PyTorch 自定义算子扩展）实现的 **FlashAttention 反向传播（Backward Pass）** 静态函数。

它接在正向传播（`forward`）之后，用于计算注意力机制中 Query ($Q$)、Key ($K$)、Value ($V$) 的梯度，即 $dQ$、$dK$、$dV$。

---

### 关键组件与逐行解析

#### 1. 结构与张量准备

```python
q, k, v, o, M = ctx.saved_tensors
assert do.is_contiguous()
assert q.stride() == k.stride() == v.stride() == o.stride() == do.stride()

```

* **前向传播保留数据**：从 `ctx.saved_tensors` 中取出前向计算时保存的 $Q, K, V$ 张量、前向输出 $O$（`o`）以及 Log-Sum-Exp 归一化因子/最大值 $M$。
* **连续性校验**：要求传入的梯度 `do`（对输出 $O$ 的梯度 $\frac{\partial L}{\partial O}$）内存连续，并且各张量的步长（Stride）模式一致，以保证在 GPU 显存高效加载。

```python
dq = torch.empty_like(q)
dk = torch.empty_like(k)
dv = torch.empty_like(v)
BATCH, N_HEAD, N_CTX = q.shape[:3]

```

* **分配输出梯度内存**：`dq`, `dk`, `dv` 用于存储最终要返还给上游的反向梯度，形状与 $Q, K, V$ 保持一致。
* **抽取维度**：提取 Batch 大小、注意力头数 `N_HEAD` 和序列长度 `N_CTX`。

---

#### 2. 超参数设置与缩放预处理

```python
PRE_BLOCK = 128
NUM_WARPS, NUM_STAGES = 4, 5
BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
BLK_SLICE_FACTOR = 2
RCP_LN2 = 1.4426950408889634  # = 1.0 / ln(2)
arg_k = k * (ctx.sm_scale * RCP_LN2)

```

* **分块与性能参数**：定义了分块计算的大小（`BLOCK_M1`, `BLOCK_N1` 等）以及 GPU 线程束（`NUM_WARPS`）和流水线阶段数（`NUM_STAGES`），用于优化 Triton Kernel 的 SRAM 读写和指令级并行。
* **底数转换缩放**：Triton 中的指数计算常常以 $2^x$（`exp2`）替代标准的 $e^x$（`exp`）以提升硬件执行速度。这里乘以 `RCP_LN2` ($1/\ln 2$) 和 Scaling 因子 `sm_scale` ($\frac{1}{\sqrt{d}}$)，提前对 $K$ 进行预缩放。

---

#### 3. 预处理 Kernel（计算 $D$ / `delta` 变量）

```python
assert N_CTX % PRE_BLOCK == 0
pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
delta = torch.empty_like(M)
_attn_bwd_preprocess[pre_grid](
    o, do,
    delta,
    BATCH, N_HEAD, N_CTX,
    BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM
)

```

* **数学背景**：FlashAttention 反向传播中，Softmax 梯度的计算涉及公式中的交叉项：

$$D_i = \sum_{j} O_{ij} \circ dO_{ij}$$



也就是输出 $O$ 与其梯度 $dO$ 的按元素逐项相乘再按头/序列归约求和。
* **预处理内核**：启动 `_attn_bwd_preprocess` 内核，按 `PRE_BLOCK`（128）为块并行计算中间变量 `delta`（即 $D$），为接下来的主算子做准备。

---

#### 4. 反向传播主 Kernel（计算 $dQ, dK, dV$）

```python
grid = (N_CTX // BLOCK_N1, 1, BATCH * N_HEAD)
_attn_bwd[grid](
    q, arg_k, v, ctx.sm_scale, do, dq, dk, dv,
    M, delta,
    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
    N_HEAD, N_CTX,
    BLOCK_M1=BLOCK_M1, BLOCK_N1=BLOCK_N1,
    BLOCK_M2=BLOCK_M2, BLOCK_N2=BLOCK_N2,
    BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,
    HEAD_DIM=ctx.HEAD_DIM,
    num_warps=NUM_WARPS,
    num_stages=NUM_STAGES,
    CAUSAL=ctx.causal,
)

```

* **网格规划**：按照序列分块（`N_CTX // BLOCK_N1`）以及 Batch 和 Head 的组合维度组织 GPU 网格（`Grid`）。
* **核心 Kernel**：启动 FlashAttention 的核心反向算子 `_attn_bwd`。它利用重计算（Recomputation）技巧，在有限的 SRAM 中重新构造注意力权重矩阵 $S$ 和 $P$，结合 `delta` 与 `do` 一次性累加算出 $dQ, dK, dV$。
* **因果掩码**：将 `CAUSAL=ctx.causal` 传入，如果开启了因果掩码（例如 GPT 类的自回归模型）， Kernel 内会自动跳过上三角部分的无效计算。

---

#### 5. 返回梯度

```python
return dq, dk, dv, None, None, None, None

```

根据 PyTorch 的 `autograd.Function` 规范，`backward` 函数返回的梯度数量和顺序必须与 `forward` 方法的输入参数严格一一对应：

1. `dq` 对应 $Q$ 的梯度
2. `dk` 对应 $K$ 的梯度
3. `dv` 对应 $V$ 的梯度
4. 后续的 `None` 对应 `forward` 接受的其他非张量或不需要求导的超参数（如 `sm_scale`, `causal` 等）。

---

### 总结

这段代码的核心思想在于**FlashAttention 的内存高效反向传播**：

1. 不在显存中保存昂贵的 $N \times N$ 注意力矩阵，仅保存对角归一化因子 $M$ 和前向输出 $O$。
2. 先通过一个小 Kernel `_attn_bwd_preprocess` 计算出用于 Softmax 求导的偏置矩阵 `delta`。
3. 再通过主 Kernel `_attn_bwd` 重新生成注意力权重，分块并行地计算出 $dQ, dK, dV$ 并返回。


## 为什么 HEAD_DIM=ctx.HEAD_DIM，为什么HEAD_DIM不用q.shape[3]？ 

这里主要有 **内存布局与对齐优化** 以及 **类型/语义分离** 两方面的工程考量：

### 1. 应对 4D 与 3D/5D 等不同张量形状（维度解耦）

在实际深度学习框架（如 PyTorch 或 Transformer 库）中，注意力张量在传入自定义 Kernel 前的**维度排布并不总是固定的 4D `[Batch, Head, Seq_len, Head_dim]**`：

* 很多高效实现会使用 **3D Packed 布局**（例如把 `Batch` 和 `N_HEAD` 打平为 `[Batch * N_HEAD, N_CTX, Head_dim]`，或者在 Variable Length/FlashAttention 官方实现中直接打平序列为 `[Total_tokens, N_HEAD, Head_dim]`）。
* 如果使用 `HEAD_DIM = q.shape[3]`，代码就会**强绑定输入必须是 4D 张量**。一旦前面做过 `reshape` 或打包（Packing），`q.shape[3]` 就会抛出 IndexError。
* `ctx.HEAD_DIM` 通常是在前向传播（`forward`）建立上下文时保存的显式整数（甚至是编译期常量编译到 Triton 内核中的元参数）。

### 2. Triton 算子编译的静态常量优化（最重要的性能原因）

Triton 内核编译时极度依赖 **`HEAD_DIM` 的静态已知性**（Static Specialization）：

* GPU 的 Shared Memory（SRAM）分配、向量化加载指令（如 `tl.load` 一次读取 128 位/256 位）、以及 Tile 的 Block 布局映射，都需要在**编译 Triton Kernel 脚本时就知道 `HEAD_DIM` 的精确数值**（例如 64, 128, 256）。
* 通过将 `ctx.HEAD_DIM` 作为编译期 constexpr / meta-parameter 显式传入（或者作为固定的配置参数传递），Triton 编译器可以自动针对特定的 `HEAD_DIM` 生成极度优化的机器码（例如根据 `HEAD_DIM=64` 或 `128` 自动做 Unroll 展开和向量化对齐）。
* 如果直接取 `q.shape[3]`，它在 Python 运行时层只是一个普通的动态 Tensor 维度，不如前向传播中已经显式验证并标记好的 `ctx.HEAD_DIM` 明确。

---

### 总结比较

| 方式 | 优点 | 缺点 |
| --- | --- | --- |
| **`q.shape[:3]`** | 提取动态的 Batch / 序列长度维度（这些是运行时变化的，如 Padding 或变长输入）。 | 依赖输入至少有 3 个维度。 |
| **`ctx.HEAD_DIM`** | 1. 保证与前向传播编译配置强一致。<br>

<br>2. 作为 **Compile-time Constant** 触发 Triton 内存对齐和向量化编译优化。<br>

<br>3. 兼容多种 Tensor 存储 shape。 | 需要在前向传播时提前在 `ctx` 中存入。 |




## _attn_bwd_preprocess

这段代码是 FlashAttention 反向传播预处理阶段的 **Triton Kernel 函数**（`_attn_bwd_preprocess`）。

它的主要工作是计算 FlashAttention 反向传播中用于 Softmax 求导的核心中间变量 $\Delta_i$（在部分文献中写作 $D_i$ 或 $L_i$）：


$$\Delta_i = \sum_{d} O_{i, d} \cdot dO_{i, d}$$


即：对前向输出矩阵 $O$ 和其上游梯度 $dO$ 进行**按元素相乘，并在特征维度（`HEAD_DIM`）上求和**。

---

### 一、 代码逐行深度解析

#### 1. 线程块（Program ID）与偏移量计算

```python
off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
off_hz = tl.program_id(1)
off_n = tl.arange(0, HEAD_DIM)

```

* **并行维度划分**：
* `program_id(0)`：负责序列长度维度 `N_CTX` 的分块，第 $i$ 个 Block 处理序列中从 `tl.program_id(0) * BLOCK_M` 开始的 `BLOCK_M` 个 Token。
* `program_id(1)`：负责 Batch 与 Head 的组合维度（`Z * H`，对应外层的 `off_hz`）。


* **偏移量构建**：
* `off_m`：长度为 `[BLOCK_M]` 的一维数组，代表当前块处理的 Token 索引。
* `off_n`：长度为 `[HEAD_DIM]` 的一维数组，代表特征维度索引。



---

#### 2. 显存地址计算与数据加载

```python
# load
o = tl.load(O + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :])
do = tl.load(DO + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :]).to(tl.float32)

```

* **基址与二维二维广播（Broadcasting）寻址**：
* `O + off_hz * HEAD_DIM * N_CTX`：定位到特定的 Batch 和 Head 起始地址。
* `off_m[:, None] * HEAD_DIM`：形状为 `[BLOCK_M, 1]`，计算 Token 的行偏移。
* `off_n[None, :]`：形状为 `[1, HEAD_DIM]`，计算特征维度的列偏移。
* 利用广播机制相加，得到一个 `[BLOCK_M, HEAD_DIM]` 的二维指针矩阵，一次性加载整个 Block 的数据。


* **精度转换**：`do` 被显式转换为 `tl.float32`，以防止后续点积乘加时发生数值溢出或精度损失（FlashAttention 内部累加通常强制使用 FP32）。

---

#### 3. 点积与归约求和

```python
delta = tl.sum(o * do, axis=1)

```

* `o * do`：按元素相乘，形状仍为 `[BLOCK_M, HEAD_DIM]`。
* `tl.sum(..., axis=1)`：沿着 `axis=1`（即 `HEAD_DIM` 维度）进行规约求和，得到形状为 `[BLOCK_M]` 的一维向量 `delta`。

---

#### 4. 写回显存

```python
# write-back
tl.store(Delta + off_hz * N_CTX + off_m, delta)

```

* 寻址：`Delta` 的形状为 `[Batch * N_HEAD, N_CTX]`。
* 将当前 Block 算好的 `[BLOCK_M]` 个 Token 的 $\Delta$ 值写回显存。

---

### 二、 为什么 `tl.store` 没有使用 `mask`？

在 Triton 中，`tl.load` 和 `tl.store` 使用 `mask` 通常是为了解决**越界访问（Out-of-Bounds Access）**的问题。这段代码之所以不需要 `mask`，是由**外层 Grid 的硬约束与内存对齐条件**共同决定的：

#### 1. 前置条件保证了序列长度整除（无尾块越界）

在前置的 Python 调用代码中，有一行硬性断言（Assert）：

```python
assert N_CTX % PRE_BLOCK == 0
pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)

```

* 启动 Kernel 时，Grid 的第 0 维大小被严格设为了 `N_CTX // PRE_BLOCK`。
* 这意味着：**所有的分块恰好能完美铺满整个序列长度 `N_CTX**`，不会产生处理不满一个 `BLOCK_M` 的“边缘尾块”（Partial Block）。
* 因此，`off_m` 中的最大索引 `(N_CTX // BLOCK_M - 1) * BLOCK_M + (BLOCK_M - 1)` 刚好等于 `N_CTX - 1`，永远不可能越界。

#### 2. `HEAD_DIM` 维度同样不会越界

* `off_n` 的范围是 `0` 到 `HEAD_DIM - 1`。在现代 GPU 注意力实现中，`HEAD_DIM` 也是固定且对齐的值（如 64, 128, 256）。
* 加载时 `off_n` 刚好完全覆盖 `HEAD_DIM` 维度，无多余偏移。

#### 3. 性能（Performance）考虑

在 GPU 编程中，**带 Mask 的读写会引入额外的分支判断和硬件掩码指令**。
在能够保证内存对齐和块整除的前提下，去掉 `mask` 可以：

1. **减少 SASS 汇编指令数**，消除分支预测开销。
2. 触发 GPU 显存的最佳合并访问（Coalesced Memory Access）与向量化读写（Vectorized Load/Store），从而最大化显存带宽利用率。


## _attn_bwd

```python
@triton.jit
def _attn_bwd(Q, K, V, sm_scale,  #
              DO,  #
              DQ, DK, DV,  #
              M, D,
              # shared by Q/K/V/DO.
              stride_z, stride_h, stride_tok, stride_d,  #
              H, N_CTX,  #
              BLOCK_M1: tl.constexpr,  #
              BLOCK_N1: tl.constexpr,  #
              BLOCK_M2: tl.constexpr,  #
              BLOCK_N2: tl.constexpr,  #
              BLK_SLICE_FACTOR: tl.constexpr,  #
              HEAD_DIM: tl.constexpr):
    LN2: tl.constexpr = 0.6931471824645996  # = ln(2)

    bhid = tl.program_id(2)
    off_chz = (bhid * N_CTX).to(tl.int64)
    adj = (stride_h * (bhid % H) + stride_z * (bhid // H)).to(tl.int64)
    pid = tl.program_id(0)

    # offset pointers for batch/head
    Q += adj
    K += adj
    V += adj
    DO += adj
    DQ += adj
    DK += adj
    DV += adj
    M += off_chz
    D += off_chz

    # load scales
    offs_k = tl.arange(0, HEAD_DIM)

    start_n = pid * BLOCK_N1
    start_m = start_n

    MASK_BLOCK_M1: tl.constexpr = BLOCK_M1 // BLK_SLICE_FACTOR
    offs_n = start_n + tl.arange(0, BLOCK_N1)

    dv = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)

    # load K and V: they stay in SRAM throughout the inner loop.
    k = tl.load(K + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
    v = tl.load(V + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)

    num_steps = BLOCK_N1 // MASK_BLOCK_M1

    dk, dv = _attn_bwd_dkdv(dk, dv,  #
                            Q, k, v, sm_scale,  #
                            DO,  #
                            M, D,  #
                            stride_tok, stride_d,  #
                            H, N_CTX,  #
                            MASK_BLOCK_M1, BLOCK_N1, HEAD_DIM,  #
                            start_n, start_m, num_steps,  #
                            MASK=True  #
                            )

    start_m += num_steps * MASK_BLOCK_M1
    num_steps = (N_CTX - start_m) // BLOCK_M1

    # Compute dK and dV for non-masked blocks.
    dk, dv = _attn_bwd_dkdv(  #
        dk, dv,  #
        Q, k, v, sm_scale,  #
        DO,  #
        M, D,  #
        stride_tok, stride_d,  #
        H, N_CTX,  #
        BLOCK_M1, BLOCK_N1, HEAD_DIM,  #
        start_n, start_m, num_steps,  #
        MASK=False  #
    )

    dv_ptrs = DV + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dv_ptrs, dv)

    # Write back dK.
    dk *= sm_scale
    dk_ptrs = DK + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dk_ptrs, dk)

    # THIS BLOCK DOES DQ:
    start_m = pid * BLOCK_M2
    end_n = start_m + BLOCK_M2

    MASK_BLOCK_N2: tl.constexpr = BLOCK_N2 // BLK_SLICE_FACTOR
    offs_m = start_m + tl.arange(0, BLOCK_M2)

    q = tl.load(Q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
    dq = tl.zeros([BLOCK_M2, HEAD_DIM], dtype=tl.float32)
    do = tl.load(DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)

    m = tl.load(M + offs_m)
    m = m[:, None]

    # Compute dQ for masked (diagonal) blocks.
    # NOTE: This code scans each row of QK^T backward (from right to left,
    # but inside each call to _attn_bwd_dq, from left to right), but that's
    # not due to anything important.  I just wanted to reuse the loop
    # structure for dK & dV above as much as possible.
    num_steps = BLOCK_M2 // MASK_BLOCK_N2
    dq = _attn_bwd_dq(dq, q, K, V,  #
                      do, m, D,  #
                      stride_tok, stride_d,  #
                      H, N_CTX,  #
                      BLOCK_M2, MASK_BLOCK_N2, HEAD_DIM,  #
                      start_m, end_n - num_steps * MASK_BLOCK_N2, num_steps,  #
                      MASK=True  #
                      )
    end_n -= num_steps * MASK_BLOCK_N2
    # stage 2
    num_steps = end_n // BLOCK_N2
    dq = _attn_bwd_dq(dq, q, K, V,  #
                      do, m, D,  #
                      stride_tok, stride_d,  #
                      H, N_CTX,  #
                      BLOCK_M2, BLOCK_N2, HEAD_DIM,  #
                      start_m, end_n - num_steps * BLOCK_N2, num_steps,  #
                      MASK=False  #
                      )
    # Write back dQ.
    dq_ptrs = DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    dq *= LN2
    tl.store(dq_ptrs, dq)
```


这段代码是 FlashAttention 算法在 Triton 中的**核心反向传播算子（`_attn_bwd`）**。

在 FlashAttention 中，为了节省显存，反向传播**不会保存巨型的 $N \times N$ 注意力权重矩阵**，而是利用正向保留的标量（如 Log-Sum-Exp 归一化因子 $M$）在 SRAM 中现场重计算（Recomputation）注意力矩阵，并同时完成对 $dQ$、$dK$、$dV$ 梯度的累加。

该算子将整个反向计算拆分为两大独立阶段：

1. **前半段（计算 $dK$ 与 $dV$）**：固定 $K$ 和 $V$ 到 SRAM 中，沿着 $Q$（即 Row/M 维度）滑动，逐块累加计算 $dK$ 和 $dV$。
2. **后半段（计算 $dQ$）**：固定 $Q$ 到 SRAM 中，沿着 $K, V$（即 Col/N 维度）滑动，逐块累加计算 $dQ$。

---

### 一、 指针偏移与张量基址初始化

```python
bhid = tl.program_id(2)
off_chz = (bhid * N_CTX).to(tl.int64)
adj = (stride_h * (bhid % H) + stride_z * (bhid // H)).to(tl.int64)
pid = tl.program_id(0)

# offset pointers for batch/head
Q += adj; K += adj; V += adj; DO += adj; DQ += adj; DK += adj; DV += adj
M += off_chz; D += off_chz

```

* `bhid`：对应第几组 `Batch × Head`。
* `adj`：根据批次与头计算出的字节/元素偏置，直接把 $Q, K, V, DO$ 以及对应的梯度张量指针偏移到当前 Batch 和 Head 的起始显存位置。
* `M` 和 `D`（即预处理算出来的 $\Delta$）：形状为 `[Batch * Head, N_CTX]`，通过 `off_chz` 定位到当前头的序列起始位置。

---

### 二、 第一阶段：计算 $dK$ 与 $dV$（固定 $K, V$，遍历 $Q$）

在这部分逻辑中，每个 Thread Block 负责序列中某一段固定的 $K$ 和 $V$（由 `start_n` 决定）：

```python
start_n = pid * BLOCK_N1
start_m = start_n

# 1. 将对应的 K, V 加载到 SRAM 中（整个内层循环保持不变）
k = tl.load(K + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
v = tl.load(V + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)

```

为处理因果掩码（Causal Masking），算子将沿 $Q$ 维度的滑动切分为两步：

#### 1. 带掩码阶段（Diagonal / Masked Blocks）

```python
num_steps = BLOCK_N1 // MASK_BLOCK_M1
dk, dv = _attn_bwd_dkdv(
    dk, dv, Q, k, v, sm_scale, DO, M, D, ...,
    start_n, start_m, num_steps, MASK=True
)

```

* **对角线区域**：当前 $K, V$ 块与 $Q$ 块在注意力矩阵对角线附近重叠。
* 此时需要开启 `MASK=True`，跳过上三角（$j > i$，即未来 Token）的无效计算。

#### 2. 无掩码阶段（Full / Non-masked Blocks）

```python
start_m += num_steps * MASK_BLOCK_M1
num_steps = (N_CTX - start_m) // BLOCK_M1

dk, dv = _attn_bwd_dkdv(
    dk, dv, Q, k, v, sm_scale, DO, M, D, ...,
    start_n, start_m, num_steps, MASK=False
)

```

* **全合法区域**：由于因果掩码的特性，因果下三角中远离对角线的块，所有的 $Q$ 都可以关注到当前 $K, V$。
* 关掉 Mask (`MASK=False`) 避免不必要的条件判断分支，全力拉满 GPU 向量化吞吐。

#### 3. 写回 $dK$ 与 $dV$

```python
# 写回 dV
tl.store(DV + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d, dv)

# 乘以 Scaling 因子后写回 dK
dk *= sm_scale
tl.store(DK + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d, dk)

```

因为 Softmax 注意力矩阵计算为 $S = \frac{Q K^T}{\sqrt{d}}$，求导链式法则下对 $K$ 的梯度包含缩放因子 $\text{sm\_scale}$（如 $\frac{1}{\sqrt{d}}$），因此乘完后写回显存。

---

### 三、 第二阶段：计算 $dQ$（固定 $Q$，遍历 $K, V$）

完成 $dK, dV$ 后，线程块重置指针，开始计算当前 Token 块对 $Q$ 的梯度 $dQ$：

```python
start_m = pid * BLOCK_M2
end_n = start_m + BLOCK_M2

# 将当前 Q, DO 以及对应的 M (Log-Sum-Exp) 加载到 SRAM
q = tl.load(Q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
do = tl.load(DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
m = tl.load(M + offs_m)[:, None]

```

同样分两步沿着列（$K, V$ 轴）滑动累加：

#### 1. 带掩码阶段（对角线块）

```python
num_steps = BLOCK_M2 // MASK_BLOCK_N2
dq = _attn_bwd_dq(
    dq, q, K, V, do, m, D, ...,
    start_m, end_n - num_steps * MASK_BLOCK_N2, num_steps, MASK=True
)

```

扫描与当前 $Q$ 块在对角线交叉的部分，开启 `MASK=True` 屏蔽未来 Token。

#### 2. 无掩码阶段（下三角块）

```python
end_n -= num_steps * MASK_BLOCK_N2
num_steps = end_n // BLOCK_N2
dq = _attn_bwd_dq(
    dq, q, K, V, do, m, D, ...,
    start_m, end_n - num_steps * BLOCK_N2, num_steps, MASK=False
)

```

沿着 $K, V$ 从右向左扫描所有可被当前 $Q$ 关注到的下三角数据块，进行纯 GEMM 重计算和 $dQ$ 累加。

#### 3. 底数转换与写回 $dQ$

```python
dq *= LN2  # 乘以 ln(2)
tl.store(DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d, dq)

```

* **为什么乘以 `LN2**`：在前向/反向计算中，硬件指令通常用 $2^x$ 代替 $e^x$ 计算 Softmax。在求导时，$\frac{d}{dx}(2^x) = 2^x \cdot \ln(2)$。为了补全底数由 $2$ 转回 $e$ 的导数系数，写回前需要乘以 $\ln(2) \approx 0.693147$。

---

### 四、 核心设计亮点总结

1. **SRAM 常驻（SRAM Reuse）**：
* 在计算 $dK, dV$ 时，$K, V$ 只显存加载 1 次，随后常驻 SRAM，循环加载 $Q$ 与 $DO$。
* 在计算 $dQ$ 时，$Q, DO$ 常驻 SRAM，循环加载 $K, V$。


2. **两阶段 Mask 切分（Two-stage Loop Unrolling）**：
* 将计算区域精确拆分为**边界带 Mask 块**（只占极少数）与**内层无 Mask 块**（占绝大多数），大幅减少 GPU 内部控制分支，达到接近理论峰值的 Tensor Core 利用率。


3. **分块切片（Slice Factor Optimization）**：
* 通过 `BLK_SLICE_FACTOR` 将对角线块切割得更细（`MASK_BLOCK_M1 = BLOCK_M1 // BLK_SLICE_FACTOR`），降低因因果掩码带来的无效计算开销。


## M_i不影响换底吗？

**答案是：完全不影响。**

在前向传播中，$M_i$（即 $\max_j S_{ij}$ 或 FlashAttention 中的 LogSumExp 归一化常数）**对于列索引 $j$ 来说是一个只与行 $i$ 相关的标量（或常量）**。

无论是从**标量偏导**的角度，还是从 **Softmax 的整体雅可比矩阵（Jacobian）与链式法则**的角度来看，$M_i$ 都不改变求导过程中系数抵消的数学结论。

下面分别从这两个视角为您详细解释原因：

---

### 一、 视角 1：标量偏导（直接对 $S_{ij}$ 求导）

在计算 $\frac{\partial P_{ij}}{\partial S_{ij}}$ 时，我们只关注**固定的某一行 $i$ 和某一列 $j$**。

1. **在前向计算中**：

$$P_{ij} = 2^{y_{ij} - M_i}$$



其中，$y_{ij} = S_{ij} \cdot \text{scale} \cdot \frac{1}{\ln 2}$。
2. **对 $S_{ij}$ 求偏导**：
在计算 $\frac{\partial P_{ij}}{\partial S_{ij}}$ 时，视 $M_i$ 为与 $S_{ij}$ 独立的变量（或常数）。根据复合函数求导法则（链式法则）：

$$\frac{\partial P_{ij}}{\partial S_{ij}} = \frac{\partial (2^{y_{ij} - M_i})}{\partial (y_{ij} - M_i)} \cdot \frac{\partial (y_{ij} - M_i)}{\partial S_{ij}}$$


3. **两项分别求导**：
* 指数项求导：$\frac{\partial (2^{u})}{\partial u} = 2^u \cdot \ln 2 = P_{ij} \cdot \ln 2$  （其中 $u = y_{ij} - M_i$）
* 内部项求导：$\frac{\partial (y_{ij} - M_i)}{\partial S_{ij}} = \frac{\partial y_{ij}}{\partial S_{ij}} - 0 = \text{scale} \cdot \frac{1}{\ln 2}$


4. **相乘组合**：

$$\frac{\partial P_{ij}}{\partial S_{ij}} = \left( P_{ij} \cdot \ln 2 \right) \cdot \left( \text{scale} \cdot \frac{1}{\ln 2} \right) = P_{ij} \cdot \text{scale}$$



**结论**：减去 $M_i$ 只是在指数位置加了一个平移常数，**指数函数的求导性质 $(2^{u + C})' = 2^{u + C} \cdot \ln 2$ 完全没有改变**，$\ln 2$ 与 $\frac{1}{\ln 2}$ 依然完美抵消。

---

### 二、 视角 2：Softmax 的完整雅可比矩阵与 $\Delta_i$ 项推导

在 FlashAttention 中，$M_i$ 通常代表归一化项（如 LogSumExp，即 $M_i = \log_2 \sum_k 2^{y_{ik}}$）。

如果我们将 $M_i$ 视为 $S_{i,:}$ 的函数，完整计算 Softmax 概率矩阵 $P_{ij} = \frac{2^{y_{ij}}}{\sum_k 2^{y_{ik}}}$ 对输入 $S_{ik}$ 的偏导数：

#### 1. 雅可比矩阵元素计算：

根据商法则或复合求导：

* 当 $j = k$ 时：

$$\frac{\partial P_{ij}}{\partial S_{ij}} = P_{ij} (1 - P_{ij}) \cdot \ln 2 \cdot \left(\text{scale} \cdot \frac{1}{\ln 2}\right) = P_{ij} (1 - P_{ij}) \cdot \text{scale}$$


* 当 $j \neq k$ 时：

$$\frac{\partial P_{ij}}{\partial S_{ik}} = - P_{ij} P_{ik} \cdot \ln 2 \cdot \left(\text{scale} \cdot \frac{1}{\ln 2}\right) = - P_{ij} P_{ik} \cdot \text{scale}$$



#### 2. 链式法则求梯度 $dS_{ij}$：

损失函数 $L$ 对得分 $S_{ij}$ 的总梯度为：


$$dS_{ij} = \frac{\partial L}{\partial S_{ij}} = \sum_k \frac{\partial L}{\partial P_{ik}} \frac{\partial P_{ik}}{\partial S_{ij}} = \sum_k dP_{ik} \frac{\partial P_{ik}}{\partial S_{ij}}$$

将上面的雅可比矩阵带入：


$$dS_{ij} = \left( dP_{ij} \cdot P_{ij} (1 - P_{ij}) - \sum_{k \neq j} dP_{ik} \cdot P_{ik} P_{ij} \right) \cdot \text{scale}$$


提公因式 $P_{ij}$：


$$dS_{ij} = P_{ij} \left( dP_{ij} - \sum_k dP_{ik} P_{ik} \right) \cdot \text{scale}$$

定义 $\Delta_i = \sum_k dP_{ik} P_{ik} = \sum_k (dO_{ik} \circ O_{ik})$，即得：


$$dS_{ij} = P_{ij} \cdot (dP_{ij} - \Delta_i) \cdot \text{scale}$$

---

### 总结

$M_i$（无论是作为平移最大值还是归一化常数）在求导过程中：

1. **只作用于指数的平移量**，不影响外层的“底数 $2$”与“缩放因子 $\text{scale} \cdot \frac{1}{\ln 2}$”的导数链条；
2. **在导数内部**，求导产生的系数 $\ln 2$ 是指数函数底数固有的性质，它只与底数 $2$ 相关，与指数上加减的常数 $M_i$ 无关。

因此，$M_i$ 完全不会破坏 $\ln 2$ 与 $\frac{1}{\ln 2}$ 的相消，推导结果**依然完全成立**。