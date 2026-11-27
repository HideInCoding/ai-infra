import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function

DEVICE = triton.runtime.driver.active.get_active_torch_device()


# ---------------------------------------------------------------------------
# 1. 核心：手写 Triton 融合 GEMM + SwiGLU 内核 (双累加器，无切片)
# ---------------------------------------------------------------------------
@triton.jit
def fused_matmul_swiglu_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, 
    BLOCK_SIZE_N: tl.constexpr, 
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    
    b_gate_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    b_up_ptrs   = b_ptr + (offs_k[:, None] * stride_bk + (offs_bn[None, :] + N) * stride_bn)

    acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_up   = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_mask = offs_k[None, :] < K - k * BLOCK_SIZE_K
        b_k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
        
        a = tl.load(a_ptrs, mask=k_mask, other=0.0)
        b_gate = tl.load(b_gate_ptrs, mask=b_k_mask, other=0.0)
        b_up   = tl.load(b_up_ptrs,   mask=b_k_mask, other=0.0)
        
        acc_gate = tl.dot(a, b_gate, acc_gate)
        acc_up   = tl.dot(a, b_up,   acc_up)
        
        a_ptrs      += BLOCK_SIZE_K * stride_ak
        b_gate_ptrs += BLOCK_SIZE_K * stride_bk
        b_up_ptrs   += BLOCK_SIZE_K * stride_bk

    # ==================== 核心：Epilogue 融合 SwiGLU ====================
    sig_x1 = 1.0 / (1.0 + tl.exp(-acc_gate))
    swiglu_out = (acc_gate * sig_x1) * acc_up
    c = swiglu_out.to(tl.float16)
    # ====================================================================

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def fused_matmul_swiglu(a, b):
    assert a.shape[1] == b.shape[0], "维度不兼容"
    M, K = a.shape
    K, total_N = b.shape
    assert total_N % 2 == 0, "B 矩阵的列数必须能被 2 整除"
    N = total_N // 2

    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),)
    
    fused_matmul_swiglu_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        num_warps=4, num_stages=4
    )
    return c


# ---------------------------------------------------------------------------
# 2. 对比方案准备
# ---------------------------------------------------------------------------

def naive_swiglu_mlp(x, w_gate_up, w_down):
    intermediate = x @ w_gate_up
    x1, x2 = intermediate.chunk(2, dim=-1)
    activated = (x1 * torch.sigmoid(x1)) * x2
    return activated @ w_down

compiled_naive_mlp = torch.compile(naive_swiglu_mlp, mode="max-autotune")


# 方案 3：独立 Triton 激活函数 Kernel
@triton.jit
def _triton_swiglu_act_kernel(
    x_ptr, out_ptr, 
    N, D,
    BLOCK_SIZE: tl.constexpr
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_n < D
    
    x1_ptrs = x_ptr + pid_m * (2 * D) + offs_n
    x2_ptrs = x_ptr + pid_m * (2 * D) + D + offs_n
    out_ptrs = out_ptr + pid_m * D + offs_n
    
    x1 = tl.load(x1_ptrs, mask=mask)
    x2 = tl.load(x2_ptrs, mask=mask)
    
    sig_x1 = 1.0 / (1.0 + tl.exp(-x1.to(tl.float32)))
    out = (x1 * sig_x1) * x2
    
    tl.store(out_ptrs, out, mask=mask)
 

get_autotune_configs = [
    triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
    triton.Config({'BLOCK_SIZE': 512}, num_warps=4),
    triton.Config({'BLOCK_SIZE': 1024}, num_warps=4),
    triton.Config({'BLOCK_SIZE': 1024}, num_warps=8),
    triton.Config({'BLOCK_SIZE': 2048}, num_warps=8),
]

@triton.autotune(
    configs=get_autotune_configs,
    key=['n_elements', 'D'],  # 当元素总数或隐层维度变化时触发 autotune 重新搜索最优配置
)
@triton.jit
def _swiglu_forward_triton_kernel(
    x_ptr, out_ptr, 
    n_elements, D,
    BLOCK_SIZE: tl.constexpr # 现在作为 constexpr 元参数由 autotune 动态注入
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # 计算对应的 row 和 col
    row = offsets // D
    col = offsets % D
    
    # 逻辑总维度 2D
    offset_x1 = row * (2 * D) + col
    offset_x2 = offset_x1 + D

    x1 = tl.load(x_ptr + offset_x1, mask=mask)
    x2 = tl.load(x_ptr + offset_x2, mask=mask)

    # Sigmoid 计算
    sig_x1 = 1.0 / (1.0 + tl.exp(-x1.to(tl.float32)))
    out = (x1 * sig_x1.to(x1.dtype)) * x2

    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def _swiglu_backward_triton_kernel(
    grad_out_ptr, x_ptr, grad_x_ptr,
    n_elements, D,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    row = offsets // D
    col = offsets % D
    
    offset_x1 = row * (2 * D) + col
    offset_x2 = offset_x1 + D

    x1 = tl.load(x_ptr + offset_x1, mask=mask)
    x2 = tl.load(x_ptr + offset_x2, mask=mask)
    dy = tl.load(grad_out_ptr + offsets, mask=mask)

    sig = 1.0 / (1.0 + tl.exp(-x1.to(tl.float32)))
    dx1 = dy * x2 * sig * (1.0 + x1 * (1.0 - sig))
    dx2 = dy * x1 * sig

    tl.store(grad_x_ptr + offset_x1, dx1, mask=mask)
    tl.store(grad_x_ptr + offset_x2, dx2, mask=mask)


# 注册前向 Custom Op
@torch.library.custom_op("fused_ops::swiglu", mutates_args=(), device_types="cuda")
def swiglu_op(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    N, total_D = x.shape
    D = total_D // 2
    n_elements = N * D

    out = torch.empty((N, D), device=x.device, dtype=x.dtype)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    _swiglu_forward_triton_kernel[grid](
        x, out, 
        n_elements, D,  
    )
    return out


@swiglu_op.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    shape = list(x.shape)
    shape[-1] = shape[-1] // 2
    return x.new_empty(shape)

@torch.library.custom_op(
    "fused_ops::swiglu_backward", mutates_args=(), device_types="cuda"
) 
def swiglu_backward_op(grad_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    grad_output_contig = grad_output.contiguous()
    x_contig = x.contiguous()
    
    N, total_D = x.shape
    D = total_D // 2
    n_elements = N * D

    grad_x = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    _swiglu_backward_triton_kernel[grid](
        grad_output_contig, x_contig, grad_x,
        n_elements, D,
        BLOCK_SIZE=1024
    )
    return grad_x


# 反向算子的 Fake Kernel：梯度 grad_x 的形状和输入 x 完全一致
@swiglu_backward_op.register_fake
def _(grad_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


# 在 Autograd 绑定中调用刚刚注册的 swiglu_backward_op
def swiglu_setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def swiglu_backward(ctx, grad_output):
    (x,) = ctx.saved_tensors 
    return swiglu_backward_op(grad_output, x)


swiglu_op.register_autograd(swiglu_backward, setup_context=swiglu_setup_context)
    

def triton_act_swiglu_mlp_forward(x, w_gate_up, w_down):
    intermediate = x @ w_gate_up
    activated = swiglu_op(intermediate)
    return activated @ w_down

compiled_triton_act_mlp = torch.compile(triton_act_swiglu_mlp_forward, mode="max-autotune")

def fused_mlp_pipeline(x, w_gate_up, w_down):
    return fused_matmul_swiglu(x, w_gate_up) @ w_down

#compiled_fused_mlp_pipeline = torch.compile(fused_mlp_pipeline, mode="max-autotune")



# ---------------------------------------------------------------------------
# 3. 正确性校验与性能基准测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemError("需要 CUDA 环境")

    batch_size = 8192
    in_features = 4096
    hidden_dim = 11008

    torch.manual_seed(0)
    x = torch.randn(batch_size, in_features, device=DEVICE, dtype=torch.float16)
    w_gate_up = torch.randn(in_features, 2 * hidden_dim, device=DEVICE, dtype=torch.float16) * 0.02
    w_down = torch.randn(hidden_dim, in_features, device=DEVICE, dtype=torch.float16) * 0.02

    print("=" * 65)
    print("1. 验证手写 Triton 融合 GEMM + SwiGLU 的正确性...")
    print("=" * 65)
    
    out_native = naive_swiglu_mlp(x, w_gate_up, w_down)
    
    intermediate_triton = fused_matmul_swiglu(x, w_gate_up)
    out_triton_fused = intermediate_triton @ w_down

    max_diff = (out_triton_fused - out_native).abs().max().item()
    print(f"手写 Triton 融合算子 vs PyTorch 原生 -> 最大误差: {max_diff:.8f}")
    assert max_diff < 3e-2, "精度校验失败！"
    print("✅ 精度验证通过！\n")

    print("=" * 65)
    print("2. 性能基准测试 (包含 torch.compile 的显式 Warmup)...")
    print("=" * 65)

    num_iters = 200
    warmup = 20

    # 显式针对 torch.compile 进行预热编译（触发 Inductor 动态图捕获与 Triton JIT 编译）

    print("正在进行 torch.compile 预热编译 (Warmup)...")
    _ = compiled_naive_mlp(x, w_gate_up, w_down)
    _ = triton_act_swiglu_mlp_forward(x, w_gate_up, w_down) 
    torch.cuda.synchronize()
    print("预热完成，开始基准测试...\n")

    def benchmark_fn(func, *args):
        for _ in range(warmup):
            func(*args)
        torch.cuda.synchronize()
        
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        for _ in range(num_iters):
            func(*args)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / num_iters

    time_native = benchmark_fn(naive_swiglu_mlp, x, w_gate_up, w_down)
    time_compiled = benchmark_fn(compiled_naive_mlp, x, w_gate_up, w_down)
    time_triton_act = benchmark_fn(triton_act_swiglu_mlp_forward, x, w_gate_up, w_down)
    time_triton_fused = benchmark_fn(fused_mlp_pipeline, x, w_gate_up, w_down)

    time_triton_act_compile = benchmark_fn(compiled_triton_act_mlp, x, w_gate_up, w_down)
    #time_triton_fused_compile = benchmark_fn(compiled_fused_mlp_pipeline, x, w_gate_up, w_down)

    print(f"1. PyTorch Naive (Eager)                  耗时: {time_native:.3f} ms (基准 1.00x)")
    print(f"2. PyTorch torch.compile (Max-Autotune)   耗时: {time_compiled:.3f} ms (加速 {time_native / time_compiled:.2f}x)")
    print(f"3. Triton 独立激活函数 + torch.compile GEMM 耗时: {time_triton_act:.3f} ms (加速 {time_native / time_triton_act:.2f}x)")
    print(f"4. 手写 Triton 融合 GEMM + SwiGLU 算子     耗时: {time_triton_fused:.3f} ms (加速 {time_native / time_triton_fused:.2f}x)")
    print(f"5. [compile]Triton 独立激活函数 + torch.compile GEMM 耗时: {time_triton_act_compile:.3f} ms (加速 {time_native / time_triton_act_compile:.2f}x)")
    #print(f"6. [compile]手写 Triton 融合 GEMM + SwiGLU 算子     耗时: {time_triton_fused_compile:.3f} ms (加速 {time_native / time_triton_fused_compile:.2f}x)")
    print("=" * 65)