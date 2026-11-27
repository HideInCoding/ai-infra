import os

# 必须在导入 numba.cuda 之前设置该环境变量
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"

import numba
import numba.cuda as cuda
import numpy as np

BR = 3  # Q 的分块大小 (Row Block)
BC = 2  # K, V 的分块大小 (Col Block)
D = 2  # Head Dimension (hidden_dim)


@cuda.jit
def flash_attn_no_softmax_kernel_v0(Q, K, V, O, N):
  tid = cuda.threadIdx.x  # blockDim.x = BR = 3

  # 定义共享内存 (SRAM)
  k_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)
  v_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)
  q_smem = cuda.shared.array(shape=(BR, D), dtype=numba.float32)

  num_q_blocks = (N + BR - 1) // BR
  num_k_blocks = (N + BC - 1) // BC

  # 1. 【FA-1 核心特征】外层循环：遍历 K_j 和 V_j 分块
  for k_block_idx in range(num_k_blocks):

    # 1.1 加载 K_j, V_j 到 SRAM 并使其驻留 (改写为标准 for 循环)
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

    cuda.syncthreads()  # 确保 K_j, V_j 加载完成

    # 2. 【FA-1 核心特征】内层循环：遍历所有 Q_i 分块
    for q_block_idx in range(num_q_blocks):

      # 2.1 搬入当前 Q_i 到 SRAM
      global_q_row = q_block_idx * BR + tid
      if global_q_row < N:
        for d in range(D):
          q_smem[tid, d] = Q[global_q_row, d]
      else:
        for d in range(D):
          q_smem[tid, d] = numba.float32(0.0)

      cuda.syncthreads()

      # 2.2 读取 HBM 中上一次外层循环写下的中间结果 O_old (支持任意 D)
      o_accum = cuda.local.array(shape=(D,), dtype=numba.float32)
      
      # 初始化为 0
      for d in range(D):
          o_accum[d] = numba.float32(0.0)

      if global_q_row < N:
          for d in range(D):
              o_accum[d] = O[global_q_row, d]

      # 2.3 计算当前分块贡献 S_ij * V_j，累加到 o_accum
      if global_q_row < N:
        for j in range(BC):
          global_k_row = k_block_idx * BC + j
          if global_k_row < N:
            S_ij = numba.float32(0.0)
            for d in range(D):
              S_ij += q_smem[tid, d] * k_smem[j, d]

            for d in range(D):
              o_accum[d] += S_ij * v_smem[j, d]

        # 2.4 写回（覆写）HBM 中的 O
        for d in range(D):
          O[global_q_row, d] = o_accum[d]

      cuda.syncthreads()  # 确保 q_smem 可被下一个 Q_i 安全覆盖


def flash_attn_forward_v0(Q_np, K_np, V_np):
  N = Q_np.shape[0]
  d = Q_np.shape[1]
  assert d == D, "Head dimension must match template dimension D=2"

  O_np = np.zeros_like(Q_np)

  # 将 NumPy 数组拷贝到 GPU 设备内存
  Q_device = cuda.to_device(Q_np)
  K_device = cuda.to_device(K_np)
  V_device = cuda.to_device(V_np)
  O_device = cuda.to_device(O_np)

  grid_size = 1
  block_size = BR  # 线程数与 BR 对齐

  # 启动 Kernel
  flash_attn_no_softmax_kernel_v0[grid_size, block_size](
      Q_device, K_device, V_device, O_device, N
  )

  cuda.synchronize()
  return O_device.copy_to_host()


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

  # 1. NumPy 参考基准
  O_ref = np.matmul(np.matmul(Q, K.T), V)

  # 2. 无 atomicAdd 的 Numba CUDA Kernel
  O_kernel = flash_attn_forward_v0(Q, K, V)

  print("=== Reference Result (NumPy MatMul) ===\n", O_ref, "\n")
  print("=== CUDA Kernel Result (Numba FA-v0 No Atomic) ===\n", O_kernel, "\n")

  if np.allclose(O_ref, O_kernel, rtol=1e-4, atol=1e-4):
    print(
        "[SUCCESS] 验证成功！无 atomicAdd 的 FA-v0 结果与 NumPy 完全一致！"
    )
  else:
    print("[FAILED] 计算结果存在偏差！")


if __name__ == "__main__":
  run_test()