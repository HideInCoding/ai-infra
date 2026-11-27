from numba import cuda
import numpy as np
from numpy.typing import NDArray
from numba.cuda.cudadrv.devicearray import DeviceNDArray


@cuda.jit(debug=True, opt=False)
def matadd_kernel(
    x: DeviceNDArray,
    y: DeviceNDArray,
    out: DeviceNDArray,
) -> None:
    # 获取二维全局线程索引：row 对应行 (y轴)，col 对应列 (x轴)
    col, row = cuda.grid(2)
    
    # 获取矩阵的行列大小时，可以直接利用数组的 shape 属性
    rows, cols = out.shape
    
    # 双维度越界保护
    if row < rows and col < cols:
        out[row][col] = x[row, col] + y[row, col]


def validate_result(
    x: NDArray,
    y: NDArray,
    out: NDArray,
) -> None:
    out_ref = x + y
    print(f"out{out.shape} = x{x.shape} + y{y.shape}")
    print("Max error:", np.max(np.abs(out_ref - out)))
    assert np.allclose(out_ref, out)


def run_matadd(
    rows: int,
    cols: int,
    dtype: np.dtype = np.float64,
    seed: int = 1234,
    validate: bool = True,
) -> None:
    
    np.random.seed(seed)

    # 1. 创建二维矩阵输入
    x = np.random.rand(rows, cols).astype(dtype)
    out_dev = cuda.device_array_like(x)

    # 2. 定义二维线程块大小 (例如 16x16 = 256 个线程每块)
    threadsperblock = (16, 16)
    
    # 3. 计算二维网格（Blocks per Grid）大小
    blockspergrid_x = (cols + threadsperblock[0] - 1) // threadsperblock[0]
    blockspergrid_y = (rows + threadsperblock[1] - 1) // threadsperblock[1]
    blockspergrid = (blockspergrid_x, blockspergrid_y)

    x_dev = cuda.to_device(x)
    
    # 4. 启动二维配置的核函数
    matadd_kernel[blockspergrid, threadsperblock](x_dev, x_dev, out_dev)
    out = out_dev.copy_to_host()

    if validate:
        validate_result(x, x, out)


if __name__ == "__main__":
    # 测试一个 3000 x 3000 的矩阵加法
    run_matadd(3000, 3000, validate=True)