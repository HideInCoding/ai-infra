nsys profile -t cuda,nvtx,osrt --stats=true --force-overwrite=true -o async_stream python async_stream.py

https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/

TORCH_LOGS="output_code" python fusion_example.py



## V100实验

### 1. custom_ops_swiglu.py 

```bash
export TORCH_CUDA_ARCH_LIST="7.0"
```

```bash
(triton-lab) lili@47ff1789f6ce:~/triton-lab-cp$ python custom_ops_swiglu.py 

=================================================================
1. PyTorch 原生组合 (Eager)       耗时 : 1.665 ms  (基准 1.00x)
2. 手写 C++/CUDA 融合 Kernel       耗时 : 0.775 ms  (加速 2.15x)
3. 手写 Triton 融合 Kernel         耗时 : 0.768 ms  (加速 2.17x)
4. 原生组合 + torch.compile (Triton) 耗时 : 1.039 ms  (加速 1.60x)
=================================================================
```

### 2. custom_ops_swiglu_full.py

V100必须改小块大小，否则卡死。

```python
fused_matmul_swiglu_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, # 减小 Block 尺寸
        GROUP_SIZE_M=8,
        num_warps=4, num_stages=2 # 降低 stages 减少显存和编译负担
    )
```

还必须修改`mode="default"`：

```python
#compiled_naive_mlp = torch.compile(naive_swiglu_mlp, mode="max-autotune")
compiled_naive_mlp = torch.compile(naive_swiglu_mlp, mode="default")

```

```bash
(triton-lab) lili@47ff1789f6ce:~/triton-lab-cp$ python custom_ops_swiglu_full.py
1. PyTorch Naive (Eager)                  耗时: 26.280 ms (基准 1.00x)
2. PyTorch torch.compile (Max-Autotune)   耗时: 25.057 ms (加速 1.05x)
3. Triton 独立激活函数 + torch.compile GEMM 耗时: 25.115 ms (加速 1.05x)
4. 手写 Triton 融合 GEMM + SwiGLU 算子     耗时: 132.588 ms (加速 0.20x)
=================================================================
```
 

