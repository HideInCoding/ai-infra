import numpy as np

# ==========================================
# 1. 不安全的 Softmax（Naive Softmax）
# ==========================================
def unsafe_softmax(x):
    # 转换为 numpy 数组
    arr = np.array(x, dtype=np.float32)
    
    # 计算 e^(x_i) 并求和
    exp_x = np.exp(arr)  # 如果 arr[i] >= 89，直接产生溢出警告并变为 Inf！
    sum_exp = np.sum(exp_x)
    
    # 归一化 (Inf / Inf -> NaN)
    return exp_x / sum_exp

# ==========================================
# 2. 安全的 Softmax（Safe Numerically Stable Softmax）
# ==========================================
def safe_softmax(x):
    arr = np.array(x, dtype=np.float32)
    if arr.size == 0:
        return np.array([])

    # 第一步：找到输入向量中的最大值 x_max
    max_val = np.max(arr)

    # 第二步：计算 e^(x_i - x_max) 并求和（利用 NumPy 的广播机制）
    exp_x = np.exp(arr - max_val)  # 指数上限被限制为 e^0 = 1.0，绝不溢出
    sum_exp = np.sum(exp_x)

    # 第三步：归一化
    return exp_x / sum_exp

# ==========================================
# 测试验证
# ==========================================
if __name__ == "__main__":
    # 情况 A: 正常较小的数值输入
    normal_input = [1.0, 2.0, 3.0]
    print("--- 正常数值输入 {1, 2, 3} ---")
    print("Unsafe Softmax[0]:", unsafe_softmax(normal_input)[0])
    print("Safe Softmax[0]:  ", safe_softmax(normal_input)[0])

    print("\n----------------------------------------\n")

    # 情况 B: 较大数值输入（如大模型未归一化的 Logits）
    large_input = [100.0, 101.0, 102.0]
    print("--- 大数值输入 {100, 101, 102} ---")
    
    # 运行 unsafe_softmax 时会触发 RuntimeWarning: overflow encountered in exp
    unsafe_res = unsafe_softmax(large_input)
    print("Unsafe Softmax:", unsafe_res)  # 输出 [nan nan nan]

    safe_res = safe_softmax(large_input)
    print("Safe Softmax:  ", safe_res)     # 输出正确的概率分布 [ 0.09003057 0.24472848 0.66524095 ]