import torch
import numpy as np

def print_tensor(t):
    print(f"{t.shape=}")
    print(f"{t.stride()=}")

    t_cpu = t.detach().cpu()
    # 映射 NumPy dtype
    np_dtype = torch.tensor([], dtype=t.dtype).numpy().dtype

    # 直接使用 np.ctypeslib 从物理数据指针指针生成 NumPy 视图（零拷贝）
    storage_np = np.ctypeslib.as_array(
        (np.ctypeslib.ctypes.c_byte * t_cpu.untyped_storage().nbytes()).from_address(
            t_cpu.data_ptr()
        )
    ).view(np_dtype)
    print(f"实际物理存储：{storage_np}")
    print("逻辑视图：")
    print(t)

def func1():
    print("********如果Tensor是连续的，reshape可以不用改变物理存储*********")

    t = torch.arange(6).reshape(2, 3)
    print_tensor(t)

    t = t.reshape(3, 2)
    print("========reshape成(3, 2)之后==========")
    print_tensor(t)
    print()
func1()

def func2():
    print("********如果Tensor是连续的，transpose可以不用改变物理存储。*********")
    
    t = torch.arange(6).reshape(2, 3)
    print_tensor(t)

    t = t.transpose(1, 0)
    print("========transpose之后==========")
    print_tensor(t)    
    print()

func2()



def check_contiguous_manual(t):
    shape = t.shape
    stride = t.stride()

    # 从最后一维往前倒推验证
    expected_stride = 1
    for i in range(len(shape) - 1, -1, -1):
        # 如果维度大小为 1，该维度的 stride 不影响连续性，可跳过
        if shape[i] == 1:
            continue
        if stride[i] != expected_stride:
            return False
        expected_stride *= shape[i]
    return True

def func3():
    print("********转置后张量不再连续*********")
    t = torch.arange(6).reshape(2, 3)
    print_tensor(t)
    print("--------用pytorch方法判断是否连续---------")
    print(f"{t.is_contiguous()=}")

    print("~~~~~~~~用自己写的方法判断是否练习~~~~~~~~~")
    print(f"{check_contiguous_manual(t)=}")

    t = t.transpose(1, 0)
    print("========transpose之后==========")
    print_tensor(t)  

    print("--------用pytorch方法判断是否连续---------")
    print(f"{t.is_contiguous()=}")

    print("~~~~~~~~用自己写的方法判断是否练习~~~~~~~~~")
    print(f"{check_contiguous_manual(t)=}")
    print()

func3()


def func4():
    print("********不连续的张量不能view，可以reshape，但是需要移动数据*********")
    t = torch.arange(6).reshape(2, 3)
    t = t.transpose(1, 0)
    print_tensor(t)

    try:
        # 非连续张量调用 view 会抛出 RuntimeError
        t.view(2, 3)
    except RuntimeError as e:
        print("\n捕获到预期异常：")
        print(f"异常类型: {type(e).__name__}")
        print(f"异常信息: {e}")

    t = t.reshape(2, 3)
    print("========不连续张量reshape之后==========")
    print_tensor(t)
    print()

func4()


def is_same_storage(x, y):
    return x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()

    
def func5():
    print("********切片会产生不连续张量*********")
    t = torch.arange(6).reshape(2, 3)
    print_tensor(t)

    s1 = t[:, :2]
    print("=============s1 = t[:, :2]====================")
    print_tensor(s1)
    print(f"{is_same_storage(t, s1)=}")
    
    s2 = t[:, 1:]
    print("=============s1 = t[:, 1:]====================")
    print_tensor(s2)
    print(f"{is_same_storage(t, s2)=}")

    print()

func5()