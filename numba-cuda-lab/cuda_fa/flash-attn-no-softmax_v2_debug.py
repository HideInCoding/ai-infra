import os

# 必须在导入 numba.cuda 之前设置该环境变量
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"

import numba
import numba.cuda as cuda
import numpy as np

BR = 3  # Q 的分块大小 (Row Block)
BC = 2  # K, V 的分块大小 (Col Block)
D = 2  # Head Dimension (hidden_dim，支持任意修改)


@cuda.jit
def flash_attn_no_softmax_kernel_v2(Q, K, V, O, N):
  q_block_idx = cuda.blockIdx.x
  tid = cuda.threadIdx.x  # blockDim.x = BR = 3

  # 1. Shared Memory 空间
  q_smem = cuda.shared.array(shape=(BR, D), dtype=numba.float32)
  k_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)
  v_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)

  # 2. 线程私有寄存器数组（尺寸 D），用 cuda.local.array 动态适配任意 D
  o = cuda.local.array(shape=(D,), dtype=numba.float32)
  for d in range(D):
    o[d] = numba.float32(0.0)

  # 3. 一次性将当前 Q_i 分块加载至 Shared Memory
  global_q_row = q_block_idx * BR + tid
  if tid < BR:
    if global_q_row < N:
      for d in range(D):
        q_smem[tid, d] = Q[global_q_row, d]
    else:
      for d in range(D):
        q_smem[tid, d] = numba.float32(0.0)
  cuda.syncthreads()

  # 4. 遍历所有 KV 分块 (一共 num_k_blocks 个)
  num_k_blocks = (N + BC - 1) // BC

  for k_block_idx in range(num_k_blocks):
    # 4.1 协同加载 K_j 与 V_j 分块 (跨步循环支持 BR != BC)
    for row in range(tid, BC, cuda.blockDim.x):
      global_k_row = k_block_idx * BC + row
      if global_k_row < N:
        for d in range(D):
          k_smem[row, d] = K[global_k_row, d]
          v_smem[row, d] = V[global_k_row, d]
      else:
        for d in range(D):
          k_smem[row, d] = numba.float32(0.0)
          v_smem[row, d] = numba.float32(0.0)
    cuda.syncthreads()

    # 4.2 计算局部点积与向量累加
    if tid < BR:
      for j in range(BC):
        S_ij = numba.float32(0.0)
        for d in range(D):
          S_ij += q_smem[tid, d] * k_smem[j, d]

        for d in range(D):
          o[d] += S_ij * v_smem[j, d]
    cuda.syncthreads()

  # 5. 寄存器结果直写 Global Memory
  if tid < BR and global_q_row < N:
    for d in range(D):
      O[global_q_row, d] = o[d]


# C++ 包装 API 的 Python 对应实现
def flash_attn_forward_v2(Q_np, K_np, V_np):
  N = Q_np.shape[0]
  d = Q_np.shape[1]
  assert d == D, f"Head dimension must match defined D={D}"

  O_np = np.empty_like(Q_np)

  Q_device = cuda.to_device(Q_np)
  K_device = cuda.to_device(K_np)
  V_device = cuda.to_device(V_np)
  O_device = cuda.to_device(O_np)

  grid_size = (N + BR - 1) // BR
  block_size = BR  # 线程数与 BR 对齐

  flash_attn_no_softmax_kernel_v2[grid_size, block_size](
      Q_device, K_device, V_device, O_device, N
  )

  cuda.synchronize()
  return O_device.copy_to_host()


# 测试函数：构建 N=6, D=2 测试样例并验证正确性
def run_test():
  Q = np.array(
      [
          [1.0, 0.0],
          [0.0, 2.0],
          [1.0, 1.0],
          [2.0, 0.0],
          [0.0, 1.0],
          [1.0, 2.0],
      ],
      dtype=np.float32,
  )

  K = np.array(
      [
          [1.0, 1.0],
          [2.0, 0.0],
          [0.0, 1.0],
          [1.0, 2.0],
          [2.0, 1.0],
          [0.0, 2.0],
      ],
      dtype=np.float32,
  )

  V = np.array(
      [
          [1.0, 0.0],
          [0.0, 1.0],
          [2.0, 1.0],
          [1.0, 1.0],
          [0.0, 2.0],
          [2.0, 2.0],
      ],
      dtype=np.float32,
  )

  # 1. NumPy 标准矩阵乘法参考基准计算: O_ref = (Q @ K.T) @ V
  O_ref = np.matmul(np.matmul(Q, K.T), V)

  # 2. 自定义 Numba CUDA Kernel 计算
  O_kernel = flash_attn_forward_v2(Q, K, V)

  # 3. 输出打印对比
  print("--- Q Tensor ---\n", Q, "\n")
  print("--- K Tensor ---\n", K, "\n")
  print("--- V Tensor ---\n", V, "\n")
  print("=== Reference Result (NumPy MatMul) ===\n", O_ref, "\n")
  print("=== CUDA Kernel Result (Numba FA-v2) ===\n", O_kernel, "\n")

  # 4. 数值精度断言检查
  if np.allclose(O_ref, O_kernel, rtol=1e-4, atol=1e-4):
    print(
        "[SUCCESS] Numba CUDA Kernel 计算结果与 NumPy 标准矩阵乘法完全一致！"
    )
  else:
    print("[FAILED] 计算结果存在偏差！")


if __name__ == "__main__":
  run_test()