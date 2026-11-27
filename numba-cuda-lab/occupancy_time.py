from numba import cuda
import numpy as np
import pandas as pd
import time

@cuda.jit
def sine_series(
    x,
    y
) -> None:
    t_id = cuda.grid(1)
    if t_id >= x.size:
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


# hidden
blocks = 10000
tpb = 256
size = blocks * tpb
extent = 31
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

block_factors = [0.5, 1, 2]

trials = 1000  # number of data points collected
repetitions = 100  # number of times we run it to time a single trial

results = []
size = 32
x = np.linspace(-2*np.pi, 2*np.pi, size, dtype=np.float32)
x_dev = cuda.to_device(x)
y_dev = cuda.device_array(size, dtype=np.float32)
sine_series[1, size](x_dev, y_dev)
cuda.synchronize()

grid_shapes = [116736 // 2, 116736, 116736 * 2]

for grid_shape in grid_shapes:
    for tpb in configurations:
        blocks = (grid_shape + tpb - 1) // tpb
        size = grid_shape
        blocks = size // tpb
   
        measurements = []
        for _ in range(trials):
            x = np.linspace(-2*np.pi, 2*np.pi, size, dtype=np.float32)
            x_dev = cuda.to_device(x)
            y_dev = cuda.device_array(size, dtype=np.float32)
           
            start = time.perf_counter()
            for _ in range(repetitions):
                sine_series[blocks, tpb](x_dev, y_dev)
                cuda.synchronize()
            stop = time.perf_counter()
            measurements.append((stop - start) / repetitions)
   
        mean = np.mean(measurements)
        std = np.std(measurements)

        results.append([blocks, tpb, size, mean, std])
       
        print(blocks, "blocks, ", "tpb = ", tpb, "size = ", size, " : ",  np.round(mean * 1e9 / size, 3), "+/-", np.round(std * 1e9 / size, 3),  "ns / element")

df_time = pd.DataFrame(results, columns = ["blocks", "tpb", "size", "mean", "std"])
df_time.to_csv("timing_results.csv")