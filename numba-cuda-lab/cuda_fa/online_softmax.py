import numpy as np

# ========================================================
# 1. Online Softmax (单次遍历 动态修正求 Max 和 Sum)
# ========================================================
def online_softmax(x):
    arr = np.array(x, dtype=float)
    if arr.size == 0:
        return np.array([])

    n = arr.size
    result = np.zeros(n)

    m = -np.inf
    l = 0.0

    # 模拟单次遍历逐个元素更新（对应 C++ online_softmax）
    for i in range(n):
        val = arr[i]
        m_prev = m
        
        # 1. 更新最大值
        m = max(m_prev, val)

        # 2. 计算旧指数和的缩放因子 e^(m_prev - m)
        # 第一次迭代时 m_prev 为 -inf，np.exp(-inf) 为 0.0
        scale = np.exp(m_prev - m)

        # 3. 动态修正旧的 sum_exp，并加上新元素
        l = l * scale + np.exp(val - m)

    # 归一化计算最终概率
    for i in range(n):
        result[i] = np.exp(arr[i] - m) / l

    return result


# ========================================================
# 2. 传统 Safe Softmax (作为基准对比)
# ========================================================
def safe_softmax(x):
    arr = np.array(x, dtype=float)
    if arr.size == 0:
        return np.array([])

    # Pass 1: 全局 Max
    max_val = np.max(arr)

    # Pass 2 & 3: 求 Sum Exp 并归一化（向量化实现）
    exp_x = np.exp(arr - max_val)
    sum_exp = np.sum(exp_x)
    
    return exp_x / sum_exp


# ========================================================
# 3. Online Softmax Branching (带条件分支优化)
# ========================================================
def online_softmax_branching(x):
    arr = np.array(x, dtype=float)
    if arr.size == 0:
        return np.array([])

    n = arr.size
    result = np.zeros(n)

    m = -np.inf
    l = 0.0

    for i in range(n):
        val = arr[i]

        if val > m:
            # 路径 A：遇到了比当前 m 更大的值
            scale = np.exp(m - val)
            l = l * scale + 1.0
            m = val
        else:
            # 路径 B：当前值 val <= m，最大值保持不变
            l += np.exp(val - m)

    # 归一化计算最终概率
    for i in range(n):
        result[i] = np.exp(arr[i] - m) / l

    return result


# ========================================================
# 4. Block Online Softmax (分块 Online Softmax，GPU/Triton 常用)
# ========================================================
def block_online_softmax(x, block_size):
    arr = np.array(x, dtype=float)
    if arr.size == 0:
        return np.array([])

    n = arr.size
    result = np.zeros(n)

    m = -np.inf
    l = 0.0

    # Pass 1: 按 block_size 分块遍历（模拟硬件 SRAM / Block 级并行）
    for i in range(0, n, block_size):
        block = arr[i : i + block_size]

        # 1. 找出当前 Block 内的局部最大值
        m_block = np.max(block)

        # 2. 结合历史全局最大值 m，更新出当前步骤的新全局最大值
        m_prev = m
        m = max(m_prev, m_block)

        # 3. 计算旧指数和的缩放因子
        scale_prev = np.exp(m_prev - m)

        # 4. 计算当前 Block 内所有元素相对于新全局最大值 m 的指数和
        l_block = np.sum(np.exp(block - m))

        # 5. 动态更新全局指数和
        l = l * scale_prev + l_block

    # Pass 2: 归一化计算最终概率
    for i in range(n):
        result[i] = np.exp(arr[i] - m) / l

    return result


# ========================================================
# 测试验证
# ========================================================
if __name__ == "__main__":
    input_data = [100.0, 102.0, 101.0, 105.0, 98.0]

    res_safe = safe_softmax(input_data)
    res_online = online_softmax(input_data)
    res_online_branch = online_softmax_branching(input_data)
    res_block = block_online_softmax(input_data, block_size=3)

    print("Input: {100, 102, 101, 105, 98}\n")
    print("Safe Softmax  :  ", np.round(res_safe, 6))
    print("Online Softmax:  ", np.round(res_online, 6))
    print("Online Branching:", np.round(res_online_branch, 6))
    print("Online Block:    ", np.round(res_block, 6))