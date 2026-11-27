import torch

def check_native_fp8_support():
    if not torch.cuda.is_available():
        return False
    
    # 检查 PyTorch 软件层是否支持
    if not (hasattr(torch, 'float8_e5m2') and hasattr(torch, 'float8_e4m3fn')):
        return False
        
    # 获取当前 GPU 的算力 (major, minor)
    major, minor = torch.cuda.get_device_capability()
    
    # 硬件 FP8 需要 Ada Lovelace (>= 8.9) 或 Hopper (>= 9.0) 及以上架构
    # 注意：算力 8.0/8.6 (如 A100/RTX 30系) 也是不支持硬件 FP8 的
    return (major > 8) or (major == 8 and minor >= 9)
