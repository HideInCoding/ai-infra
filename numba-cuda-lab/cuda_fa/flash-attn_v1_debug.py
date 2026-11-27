import os

# 必须在导入 numba.cuda 之前设置该环境变量
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"

import math
import numba
import numba.cuda as cuda
import numpy as np

BR = 3  # Q 的分块大小 (Row Block)
BC = 2  # K, V 的分块大小 (Col Block)
D = 2  # Head Dimension (hidden_dim)
FLT_MAX = 3.402823466e+38  # 对应 C++ 的 FLT_MAX


@cuda.jit()
def flash_attn_v1(Q, K, V, O, L, M, N, softmax_scale):
  tid = cuda.threadIdx.x  # blockDim.x = BR = 3

  k_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)
  v_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)
  q_smem = cuda.shared.array(shape=(BR, D), dtype=numba.float32)

  num_q_blocks = (N + BR - 1) // BR
  num_k_blocks = (N + BC - 1) // BC

  # Line 5: 外层循环遍历 K_j, V_j 分块
  for k_block_idx in range(num_k_blocks):

    # Line 6: 加载 K_j, V_j 到 SRAM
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

    # Line 7: 内层循环遍历 Q_i 分块
    for q_block_idx in range(num_q_blocks):

      # Line 8: 加载 Q_i 到 SRAM
      global_q_row = q_block_idx * BR + tid

      if global_q_row < N:
        for d in range(D):
          q_smem[tid, d] = Q[global_q_row, d]
      else:
        for d in range(D):
          q_smem[tid, d] = numba.float32(0.0)

      cuda.syncthreads()

      if global_q_row < N:
        # Line 8: 从 HBM 读取历史状态 O_i, l_i, m_i
        m_i = M[global_q_row]
        l_i = L[global_q_row]

        o_i = cuda.local.array(shape=(D,), dtype=numba.float32)
        for d in range(D):
          o_i[d] = O[global_q_row, d]

        # Line 9: 计算 S_ij = Q_i * K_j^T * scale
        S_ij = cuda.local.array(shape=(BC,), dtype=numba.float32)
        for j in range(BC):
          global_k_row = k_block_idx * BC + j
          if global_k_row < N:
            score = numba.float32(0.0)
            for d in range(D):
              score += q_smem[tid, d] * k_smem[j, d]
            S_ij[j] = score * softmax_scale
          else:
            S_ij[j] = numba.float32(-FLT_MAX)

        # Line 10: 计算 \tilde{m}_{ij} = rowmax(S_ij)
        m_tilde_ij = numba.float32(-FLT_MAX)
        for j in range(BC):
          if S_ij[j] > m_tilde_ij:
            m_tilde_ij = S_ij[j]

        # Line 10: 计算 \tilde{P}_{ij} 及 \tilde{\ell}_{ij}
        P_tilde_ij = cuda.local.array(shape=(BC,), dtype=numba.float32)
        l_tilde_ij = numba.float32(0.0)
        for j in range(BC):
          global_k_row = k_block_idx * BC + j
          if global_k_row < N:
            P_tilde_ij[j] = math.exp(S_ij[j] - m_tilde_ij)
            l_tilde_ij += P_tilde_ij[j]
          else:
            P_tilde_ij[j] = numba.float32(0.0)

        # Line 11: 计算 m_i^{new} 与 \ell_i^{new}
        m_new = max(m_i, m_tilde_ij)

        alpha = math.exp(m_i - m_new)
        beta = math.exp(m_tilde_ij - m_new)
        l_new = alpha * l_i + beta * l_tilde_ij

        # Line 12: 计算归一化后的 O_i^{new}
        inv_l_new = (
            numba.float32(1.0 / l_new)
            if l_new > numba.float32(0.0)
            else numba.float32(0.0)
        )

        for d in range(D):
          p_v = numba.float32(0.0)
          for j in range(BC):
            global_k_row = k_block_idx * BC + j
            if global_k_row < N:
              p_v += P_tilde_ij[j] * v_smem[j, d]

          num = (l_i * alpha) * o_i[d] + beta * p_v
          o_i[d] = num * inv_l_new

        # Line 13: 将更新后的 O_i, \ell_i, m_i 写回 HBM
        M[global_q_row] = m_new
        L[global_q_row] = l_new
        for d in range(D):
          O[global_q_row, d] = o_i[d]

      cuda.syncthreads()  # 确保 q_smem 可被下一个 Q_i 安全覆盖


def flash_attn_forward_v1(Q_np, K_np, V_np):
  N = Q_np.shape[0]
  d = Q_np.shape[1]
  assert d == D, f"Head dimension must match template dimension D={D}"

  O_np = np.zeros_like(Q_np)
  M_np = np.full((N,), -FLT_MAX, dtype=np.float32)
  L_np = np.zeros((N,), dtype=np.float32)

  Q_device = cuda.to_device(Q_np)
  K_device = cuda.to_device(K_np)
  V_device = cuda.to_device(V_np)
  O_device = cuda.to_device(O_np)
  L_device = cuda.to_device(L_np)
  M_device = cuda.to_device(M_np)

  grid_size = 1  # 架构下必须单 Block 顺序迭代，保证 HBM O_i 的写安全
  block_size = BR  # 线程数与 BR 对齐

  softmax_scale = np.float32(1.0 / np.sqrt(np.float32(D)))

  flash_attn_v1[grid_size, block_size](
      Q_device,
      K_device,
      V_device,
      O_device,
      L_device,
      M_device,
      N,
      softmax_scale,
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

  # 1. NumPy 标准 Softmax Attention 参考基准
  scale = 1.0 / np.sqrt(np.float32(D))
  S_ref = np.matmul(Q, K.T) * scale

  # 纯 NumPy 实现的数值稳定 Softmax
  max_vals = np.max(S_ref, axis=-1, keepdims=True)
  exp_s = np.exp(S_ref - max_vals)
  P_ref = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
  O_ref = np.matmul(P_ref, V)

  # 2. FA-v1 Algorithm 1 逻辑 Numba CUDA Kernel
  O_kernel = flash_attn_forward_v1(Q, K, V)

  print("=== Reference Result (NumPy Softmax Attention) ===\n", O_ref, "\n")
  print("=== CUDA Kernel Result (Numba FA-v1 Algo1) ===\n", O_kernel, "\n")

  if np.allclose(O_ref, O_kernel, rtol=1e-4, atol=1e-4):
    print(
        "[SUCCESS] 验证成功！FlashAttention-v1 Alg1 Numba 结果与 NumPy 完全一致！"
    )
  else:
    print("[FAILED] 计算结果存在偏差！")


if __name__ == "__main__":
  if not cuda.is_available():
    print("CUDA 不可用，请检查环境！")
  else:
    run_test()