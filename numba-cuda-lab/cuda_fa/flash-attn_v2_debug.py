import math
import numba
import numba.cuda as cuda
import numpy as np

BR = 3  # Q 的分块大小 (Row Block)
BC = 2  # K, V 的分块大小 (Col Block)
D = 2  # Head Dimension (hidden_dim)
FLT_MAX = 3.402823466e+38  # 对应 C++ 的 FLT_MAX


@cuda.jit(debug=True, opt=False)
def flash_attn_v2(Q, K, V, O, L, N, softmax_scale):
  # 算法 Line 3: 外层 Grid 维度分配 Q_i
  i = cuda.blockIdx.x  # i-th block of Q
  tid = cuda.threadIdx.x  # blockDim.x = BR


  # 线程私有寄存器数组暂存 q_i
  q_i = cuda.local.array(shape=(D,), dtype=numba.float32)
  k_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)
  v_smem = cuda.shared.array(shape=(BC, D), dtype=numba.float32)

  global_q_row = i * BR + tid

  # Line 4: Load Q_i from HBM to on-chip SRAM / 寄存器
  if global_q_row < N:
    for d in range(D):
      q_i[d] = Q[global_q_row, d]
  else:
    for d in range(D):
      q_i[d] = numba.float32(0.0)

  # Line 5: On chip, initialize O_i^{(0)} = 0, l_i^{(0)} = 0, m_i^{(0)} = -inf
  O_i = cuda.local.array(shape=(D,), dtype=numba.float32)
  for d in range(D):
    O_i[d] = numba.float32(0.0)

  l_i = numba.float32(0.0)
  m_i = numba.float32(-FLT_MAX)

  Tc = (N + BC - 1) // BC  # T_c = ceil(N / B_c)

  # Line 6: for 1 <= j <= T_c do
  for j in range(Tc):

    # Line 7: Load K_j, V_j from HBM to on-chip SRAM
    for row in range(tid, BC, cuda.blockDim.x):
      global_k_row = j * BC + row
      if global_k_row < N:
        for d in range(D):
          k_smem[row, d] = K[global_k_row, d]
          v_smem[row, d] = V[global_k_row, d]
      else:
        for d in range(D):
          k_smem[row, d] = numba.float32(0.0)
          v_smem[row, d] = numba.float32(0.0)
    cuda.syncthreads()

    if global_q_row < N:
      # Line 8: On chip, compute S_i^{(j)} = Q_i * K_j^T
      S_i_j = cuda.local.array(shape=(BC,), dtype=numba.float32)
      rowmax_S = numba.float32(-FLT_MAX)

      for col in range(BC):
        global_k_row = j * BC + col
        if global_k_row < N:
          score = numba.float32(0.0)
          for d in range(D):
            score += q_i[d] * k_smem[col, d]
          score *= softmax_scale
          S_i_j[col] = score
          if score > rowmax_S:
            rowmax_S = score
        else:
          S_i_j[col] = numba.float32(-FLT_MAX)

      # Line 9: On chip, compute m_i^{(j)} = max(m_i^{(j-1)}, rowmax(S_i^{(j)}))
      m_i_prev = m_i
      m_i_j = max(m_i_prev, rowmax_S)

      # Line 9: P_tilde_i^{(j)} = exp(S_i^{(j)} - m_i^{(j)})
      P_tilde_j = cuda.local.array(shape=(BC,), dtype=numba.float32)
      rowsum_P_tilde = numba.float32(0.0)

      for col in range(BC):
        global_k_row = j * BC + col
        if global_k_row < N:
          P_tilde_j[col] = math.exp(S_i_j[col] - m_i_j)
          rowsum_P_tilde += P_tilde_j[col]
        else:
          P_tilde_j[col] = numba.float32(0.0)

      # Line 9: \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} * \ell_i^{(j-1)} + rowsum(\tilde{P}_i^{(j)})
      alpha = math.exp(m_i_prev - m_i_j)
      l_i_j = alpha * l_i + rowsum_P_tilde

      # Line 10: On chip, compute O_i^{(j)} = diag(e^{m_i^{(j-1)} - m_i^{(j)}}) * O_i^{(j-1)} + P_tilde_i^{(j)} * V_j
      for d in range(D):
        p_v = numba.float32(0.0)
        for col in range(BC):
          p_v += P_tilde_j[col] * v_smem[col, d]
        # Rescale 旧的 O_i 并加上当前分块贡献
        O_i[d] = alpha * O_i[d] + p_v

      # 更新迭代变量为第 j 步的结果
      m_i = m_i_j
      l_i = l_i_j

    cuda.syncthreads()  # 确保 SRAM 准备好接收下一个分块

  # Line 11: end for
  if global_q_row < N:
    # Line 12: On chip, compute O_i = diag(\ell_i^{(T_c)})^{-1} * O_i^{(T_c)}
    inv_l_i = (
        numba.float32(1.0 / l_i)
        if l_i > numba.float32(0.0)
        else numba.float32(0.0)
    )
    for d in range(D):
      O_i[d] *= inv_l_i

    # Line 13: On chip, compute L_i = m_i^{(T_c)} + log(\ell_i^{(T_c)})
    L_i = m_i + math.log(l_i)

    # Line 14: Write O_i to HBM as the i-th block of O
    for d in range(D):
      O[global_q_row, d] = O_i[d]

    # Line 15: Write L_i to HBM as the i-th block of L
    if L is not None:
      L[global_q_row] = L_i


# C++ 包装 API 的 Python 对应实现
def flash_attn_forward_v2(Q_np, K_np, V_np):
  N = Q_np.shape[0]
  d = Q_np.shape[1]
  assert d == D, f"Head dimension must match defined D={D}"

  O_np = np.zeros_like(Q_np)
  L_np = np.zeros((N,), dtype=np.float32)

  Q_device = cuda.to_device(Q_np)
  K_device = cuda.to_device(K_np)
  V_device = cuda.to_device(V_np)
  O_device = cuda.to_device(O_np)
  L_device = cuda.to_device(L_np)

  grid_size = (N + BR - 1) // BR
  block_size = BR

  softmax_scale = np.float32(1.0 / np.sqrt(np.float32(D)))

  flash_attn_v2[grid_size, block_size](
      Q_device, K_device, V_device, O_device, L_device, N, softmax_scale
  )

  cuda.synchronize()
  return O_device.copy_to_host(), L_device.copy_to_host()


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

  # 1. NumPy 标准 Softmax Attention 参考基准计算
  scale = 1.0 / np.sqrt(np.float32(D))
  S_ref = np.matmul(Q, K.T) * scale

  max_vals = np.max(S_ref, axis=-1, keepdims=True)
  exp_s = np.exp(S_ref - max_vals)
  sum_exp_s = np.sum(exp_s, axis=-1, keepdims=True)

  P_ref = exp_s / sum_exp_s
  O_ref = np.matmul(P_ref, V)

  # 计算 L_ref = logsumexp(S_ref)
  # logsumexp(x) = max(x) + log(sum(exp(x - max(x))))
  L_ref = max_vals.squeeze(-1) + np.log(sum_exp_s.squeeze(-1))

  # 2. 自定义 FlashAttention-2 Numba CUDA Kernel 计算
  O_kernel, L_kernel = flash_attn_forward_v2(Q, K, V)

  # 3. 输出打印对比
  print("=== Reference Result O (NumPy Softmax Attention) ===\n", O_ref, "\n")
  print("=== CUDA Kernel Result O (FA-v2) ===\n", O_kernel, "\n")

  print("=== Reference Result L (LogSumExp) ===\n", L_ref, "\n")
  print("=== CUDA Kernel Result L (FA-v2) ===\n", L_kernel, "\n")

  # 4. 数值精度断言检查
  o_match = np.allclose(O_ref, O_kernel, rtol=1e-4, atol=1e-4)
  l_match = np.allclose(L_ref, L_kernel, rtol=1e-4, atol=1e-4)

  if o_match and l_match:
    print(
        "[SUCCESS] Numba CUDA Kernel 输出 O 与 L 的计算结果均与 NumPy 参考基准完全一致！"
    )
  else:
    print("[FAILED] 计算结果存在偏差！")


if __name__ == "__main__": 
  run_test()