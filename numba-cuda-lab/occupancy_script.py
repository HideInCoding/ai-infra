from numba import cuda, float32
import numpy as np
import math
import time

@cuda.jit
def sine_series(
    x, 
    y
) -> None:
    t_id = cuda.grid(1)
    if t_id >= y.size:
        return

    x_i = x[t_id]

    value = x_i
    x_squared = x_i * x_i
    numerator = x_i * x_squared
    sign = -1
    exponent = 3
    denominator = 6  # =3!

    for _ in range(10):
        value += sign * numerator / denominator
        numerator *= x_squared
        exponent += 2
        denominator *= (exponent - 1) * exponent
        sign *= -1

    y[t_id] = value

# warmup
blocks = 1
tpb = 32
size = blocks * tpb
x = np.linspace(-2*np.pi, 2*np.pi, num=size, dtype=np.float32)
x_dev = cuda.to_device(x)
y_dev = cuda.device_array(size, dtype=np.float32)
sine_series[blocks, tpb](x_dev, y_dev)
cuda.synchronize()

configurations = [
    32, 
    96, 
    128, 
    160, # no div
    192, 
    224, # no div
    256, 
    320, # no div
    384, 
    448, # no div
    512, 
    640, # no div
    768, 
    1024, # no div
]

grid_shapes = [116736 // 2, 116736, 116736 * 2]

for grid_shape in grid_shapes:
    for tpb in configurations:
        blocks = (grid_shape + tpb - 1) // tpb
        size = grid_shape
        x = np.linspace(-2*np.pi, 2*np.pi, num=size, dtype=np.float32)
        x_dev = cuda.to_device(x)
        y_dev = cuda.device_array(size, dtype=np.float32)

        print("blocks", blocks, "tpb", tpb)
        sine_series[blocks, tpb](x_dev, y_dev)
        cuda.synchronize()
