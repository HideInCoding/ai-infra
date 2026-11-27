import torch
import triton
import triton.language as tl
from torch.autograd import Function
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------------------
# 1. 编写 CUDA Kernel & C++ 接口代码
# ---------------------------------------------------------------------------
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void swiglu_forward_kernel(
    const float* __restrict__ x, 
    float* __restrict__ out, 
    int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        int row = idx / D;
        int col = idx % D;
        
        int offset_x1 = row * (2 * D) + col;
        int offset_x2 = offset_x1 + D;
        
        float x1 = x[offset_x1];
        float x2 = x[offset_x2];
        
        float sig_x1 = sigmoid(x1);
        out[idx] = (x1 * sig_x1) * x2;
    }
}

__global__ void swiglu_backward_kernel(
    const float* __restrict__ grad_out, 
    const float* __restrict__ x, 
    float* __restrict__ grad_x, 
    int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        int row = idx / D;
        int col = idx % D;
        
        int offset_x1 = row * (2 * D) + col;
        int offset_x2 = offset_x1 + D;
        
        float x1 = x[offset_x1];
        float x2 = x[offset_x2];
        float dy = grad_out[idx];
        
        float sig = sigmoid(x1);
        float dx1 = dy * x2 * sig * (1.0f + x1 * (1.0f - sig));
        float dx2 = dy * x1 * sig;
        
        grad_x[offset_x1] = dx1;
        grad_x[offset_x2] = dx2;
    }
}

at::Tensor swiglu_forward_cuda(at::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x 必须是 CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "输入必须是 2D 矩阵 [N, 2D]");
    
    int N = x.size(0);
    int total_D = x.size(1);
    TORCH_CHECK(total_D % 2 == 0, "输入维度必须能被 2 整除");
    int D = total_D / 2;

    auto out = torch::empty({N, D}, x.options());
    
    int threads = 256;
    int blocks = (N * D + threads - 1) / threads;

    swiglu_forward_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        N, D
    );
    return out;
}

at::Tensor swiglu_backward_cuda(at::Tensor grad_out, at::Tensor x) {
    int N = x.size(0);
    int D = x.size(1) / 2;

    auto grad_x = torch::empty_like(x);
    
    int threads = 256;
    int blocks = (N * D + threads - 1) / threads;

    swiglu_backward_kernel<<<blocks, threads>>>(
        grad_out.data_ptr<float>(),
        x.data_ptr<float>(),
        grad_x.data_ptr<float>(),
        N, D
    );
    return grad_x;
}
"""

cpp_decl = """
at::Tensor swiglu_forward_cuda(at::Tensor x);
at::Tensor swiglu_backward_cuda(at::Tensor grad_out, at::Tensor x);
"""

print("正在编译 SwiGLU CUDA 融合模块...")
fused_swiglu_cuda = load_inline(
    name="fused_swiglu_cuda",
    cpp_sources=cpp_decl,
    cuda_sources=cuda_source,
    functions=["swiglu_forward_cuda", "swiglu_backward_cuda"],
    verbose=False,
)
print("C++/CUDA 模块编译成功！\n")


# ---------------------------------------------------------------------------
# 2. 使用 Triton 实现的 SwiGLU 前向与反向 Kernel
# ---------------------------------------------------------------------------
@triton.jit
def _swiglu_forward_triton_kernel(
    x_ptr, out_ptr, 
    n_elements, D,
    BLOCK_SIZE: tl.constexpr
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
    sig_x1 = 1.0 / (1.0 + tl.exp(-x1))
    out = (x1 * sig_x1) * x2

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

    sig = 1.0 / (1.0 + tl.exp(-x1))
    dx1 = dy * x2 * sig * (1.0 + x1 * (1.0 - sig))
    dx2 = dy * x1 * sig

    tl.store(grad_x_ptr + offset_x1, dx1, mask=mask)
    tl.store(grad_x_ptr + offset_x2, dx2, mask=mask)


class FusedSwiGLUTritonFunction(Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        N, total_D = x.shape
        D = total_D // 2
        n_elements = N * D

        out = torch.empty((N, D), device=x.device, dtype=x.dtype)
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        
        _swiglu_forward_triton_kernel[grid](
            x, out, 
            n_elements, D, 
            BLOCK_SIZE=1024
        )
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.contiguous()
        (x,) = ctx.saved_tensors
        N, total_D = x.shape
        D = total_D // 2
        n_elements = N * D

        grad_x = torch.empty_like(x)
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

        _swiglu_backward_triton_kernel[grid](
            grad_output, x, grad_x,
            n_elements, D,
            BLOCK_SIZE=1024
        )
        return grad_x


def triton_swiglu_act(x):
    return FusedSwiGLUTritonFunction.apply(x)


# ---------------------------------------------------------------------------
# 2. Python 包装 CUDA
# ---------------------------------------------------------------------------
class FusedSwiGLUCUDAFunction(Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        return fused_swiglu_cuda.swiglu_forward_cuda(x)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.contiguous()
        (x,) = ctx.saved_tensors
        grad_x = fused_swiglu_cuda.swiglu_backward_cuda(grad_output, x)
        return grad_x

def cuda_swiglu_act(x):
    return FusedSwiGLUCUDAFunction.apply(x)

def native_swiglu_act(x):
    x1, x2 = x.chunk(2, dim=-1)
    return (x1 * torch.sigmoid(x1)) * x2

compiled_swiglu_act = torch.compile(native_swiglu_act, mode="max-autotune")


# ---------------------------------------------------------------------------
# 3. 正确性校验与四方性能对比
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemError("未检测到 CUDA 环境，请在配备 GPU 的环境下运行。")

    batch_size, hidden_dim = 2048, 4096 * 2
    x = torch.randn(
        batch_size, hidden_dim, device="cuda", dtype=torch.float32, requires_grad=True
    )

    # -------------------------------------------------------------------------
    # 正确性校验
    # -------------------------------------------------------------------------
    print("=" * 65)
    print("1. 执行四方正确性与梯度精度校验...")
    print("=" * 65)

    y_native = native_swiglu_act(x)
    loss_native = y_native.sum()
    loss_native.backward()
    grad_native = x.grad.clone()
    x.grad.zero_()

    y_cuda = cuda_swiglu_act(x)
    loss_cuda = y_cuda.sum()
    loss_cuda.backward()
    grad_cuda = x.grad.clone()
    x.grad.zero_()

    y_triton = triton_swiglu_act(x)
    loss_triton = y_triton.sum()
    loss_triton.backward()
    grad_triton = x.grad.clone()
    x.grad.zero_()

    y_compiled = compiled_swiglu_act(x)
    loss_compiled = y_compiled.sum()
    loss_compiled.backward()
    grad_compiled = x.grad.clone()
    x.grad.zero_()

    print(f"手写 CUDA   vs 原生 -> 前向误差: {(y_cuda - y_native).abs().max().item():.8f} | 梯度误差: {(grad_cuda - grad_native).abs().max().item():.8f}")
    print(f"手写 Triton vs 原生 -> 前向误差: {(y_triton - y_native).abs().max().item():.8f} | 梯度误差: {(grad_triton - grad_native).abs().max().item():.8f}")
    print(f"torch.compile vs 原生 -> 前向误差: {(y_compiled - y_native).abs().max().item():.8f} | 梯度误差: {(grad_compiled - grad_native).abs().max().item():.8f}")

    assert (y_triton - y_native).abs().max().item() < 1e-5, "Triton 算子结果与原生实现不一致！"
    print("所有算子精度验证通过！\n")

    # -------------------------------------------------------------------------
    # 性能基准测试
    # -------------------------------------------------------------------------
    print("=" * 65)
    print("2. 四方性能测速 (包含 Warmup & 前向 + 反向)...")
    print("=" * 65)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    def measure_time_fwd_bwd(func, input_tensor, num_iters=100, warmup=20):
        for _ in range(warmup):
            if input_tensor.grad is not None:
                input_tensor.grad.zero_()
            out = func(input_tensor)
            loss = out.sum()
            loss.backward()

        torch.cuda.synchronize()
        start_evt.record()

        for _ in range(num_iters):
            input_tensor.grad.zero_()
            out = func(input_tensor)
            loss = out.sum()
            loss.backward()

        end_evt.record()
        torch.cuda.synchronize()
        return start_evt.elapsed_time(end_evt) / num_iters

    iters = 100
    time_native = measure_time_fwd_bwd(native_swiglu_act, x, num_iters=iters)
    time_cuda = measure_time_fwd_bwd(cuda_swiglu_act, x, num_iters=iters)
    time_triton = measure_time_fwd_bwd(triton_swiglu_act, x, num_iters=iters)
    time_compiled = measure_time_fwd_bwd(compiled_swiglu_act, x, num_iters=iters)

    print(f"1. PyTorch 原生组合 (Eager)       耗时 : {time_native:.3f} ms  (基准 1.00x)")
    print(f"2. 手写 C++/CUDA 融合 Kernel       耗时 : {time_cuda:.3f} ms  (加速 {time_native / time_cuda:.2f}x)")
    print(f"3. 手写 Triton 融合 Kernel         耗时 : {time_triton:.3f} ms  (加速 {time_native / time_triton:.2f}x)")
    print(f"4. 原生组合 + torch.compile (Triton) 耗时 : {time_compiled:.3f} ms  (加速 {time_native / time_compiled:.2f}x)")
    print("=" * 65)