from numba import cuda
import math
import numpy as np
from collections.abc import Iterator
import time
from tqdm import tqdm

blur_size = 15

@cuda.jit
def average_filter_kernel(
    gray_image, 
    blurred_image,
) -> None:
    x, y = cuda.grid(2)
    if (
        x < gray_image.shape[1] 
        and y < gray_image.shape[0]
    ):
        
        sum_val = 0.0
        for dy in range(-blur_size, blur_size + 1):
            y_idx = y + dy
            for dx in range(-blur_size, blur_size + 1):
                x_idx = x + dx       
                if (
                    0 <= x_idx < gray_image.shape[1]
                    and 0 <= y_idx < gray_image.shape[0]
                ):
                    sum_val += gray_image[y_idx, x_idx]
        blurred_image[y, x] = sum_val / (2 * blur_size + 1) ** 2



SOBEL_X = np.array(
    [[-1, 0, 1], 
     [-2, 0, 2], 
     [-1, 0, 1]], 
     dtype=np.float32,
)
SOBEL_Y = np.array(
    [[1, 2, 1], 
     [0, 0, 0], 
     [-1, -2, -1]], 
     dtype=np.float32,
)

@cuda.jit
def sobel_edge_detection_kernel(
    gray_image, 
    edge_image, 
) -> None:
    x, y = cuda.grid(2)
    if (
        x < gray_image.shape[1] 
        and y < gray_image.shape[0]
    ):
        const_sobel_x = cuda.const.array_like(SOBEL_X)
        const_sobel_y = cuda.const.array_like(SOBEL_Y)

        sum_val_x, sum_val_y = 0.0, 0.0
        for dy in range(-1, 2):
            y_idx = y + dy
            for dx in range(-1, 2):
                x_idx = x + dx
                if (
                    0 <= x_idx < gray_image.shape[1]
                    and 0 <= y_idx < gray_image.shape[0]
                ):
                    sum_val_x += const_sobel_x[dy + 1, dx + 1] * gray_image[y_idx, x_idx]
                    sum_val_y += const_sobel_y[dy + 1, dx + 1] * gray_image[y_idx, x_idx]
        edge_image[y, x] = math.sqrt(sum_val_x**2 + sum_val_y**2)



def generate_images(
        num_images:int = 1, 
        shape: tuple[int, int] = (1024, 1024),
        dtype = np.float32,
        pinned_memory: bool = True,
    ) -> Iterator:
    empty = cuda.pinned_array if pinned_memory else np.empty
    rng = np.random.default_rng()
    for _ in range(num_images):
        buf = empty(shape, dtype=dtype) # type: ignore
        rng.random(buf.shape, dtype=buf.dtype, out=buf) 
        yield buf 


# 为了避免内存爆掉，测试时用同一张图
# images = [m for m in generate_images(NUM_IMAGES)]

NUM_IMAGES = 1000
NUM_STREAMS = 4
HIGH_RES_SHAPE = (1024, 1024)

print(f"正在生成单张基准测试大图，分辨率: {HIGH_RES_SHAPE}...")
single_image = next(generate_images(num_images=1, shape=HIGH_RES_SHAPE, pinned_memory=True))

# 输入和输出全部复用单张大图，彻底解决内存溢出问题
images = [single_image for _ in range(NUM_IMAGES)]
single_output = cuda.pinned_array(single_image.shape, dtype=single_image.dtype)
outputs = [single_output for _ in range(NUM_IMAGES)]

streams = [cuda.stream() for _ in range(NUM_STREAMS)]

shape, dtype = single_image.shape, single_image.dtype
preallocated_device_arrays = [
    (
        cuda.device_array(shape, dtype=dtype, stream=stream),
        cuda.device_array(shape, dtype=dtype, stream=stream),
    )
    for stream in streams
]




def process(
    image, 
    stream, 
    preallocated_device_arrays,
    output,
) -> None:
    d_array1, d_array2 = preallocated_device_arrays
    cuda.to_device(image, stream=stream, to=d_array1)

    threads = (16, 32)
    blocks_x = math.ceil(image.shape[1] / threads[0])
    blocks_y = math.ceil(image.shape[0] / threads[1])
    blocks = (blocks_x, blocks_y)
    
    average_filter_kernel[blocks, threads, stream](d_array1, d_array2)
    sobel_edge_detection_kernel[blocks, threads, stream](d_array2, d_array1)
    
    d_array1.copy_to_host(output, stream=stream) 


 

# 开始计时
start_time = time.perf_counter()

for index, (image, output) in enumerate(tqdm(zip(images, outputs))):
    stream_index = index % len(streams)
    result = process(
        image,
        streams[stream_index],
        preallocated_device_arrays[stream_index], 
        output,
    )

# 显式同步所有 CUDA 流，确保所有异步任务在计时结束前真正完成
for stream in streams:
    stream.synchronize()

# 结束计时
end_time = time.perf_counter()
elapsed_time = end_time - start_time

print(f"多流流水线总耗时: {elapsed_time:.4f} 秒")




events_begin = [cuda.event() for _ in streams]
events_end = [cuda.event() for _ in streams]

[event.record(stream) for event, stream in zip(events_begin, streams)]
for index, (image, output) in tqdm(
        enumerate(zip(images, outputs))
):
    stream_index = 0 if index < 500 else index % len(streams)
    process(
        image,
        streams[stream_index],
        preallocated_device_arrays[stream_index], 
        output,
    )
[event.record(stream) for event, stream in zip(events_end, streams)]
[stream.synchronize() for stream in streams]
stream_elapsed_times = [eb.elapsed_time(ee)*0.001 for eb, ee in zip(events_begin, events_end)]
for index, elapsed_time in enumerate(stream_elapsed_times):
    print(f"Stream {index+1} finished after {elapsed_time:<.2f} s")  


print("=====use wait======")

events_begin = [cuda.event() for _ in streams]
events_end = [cuda.event() for _ in streams]
event_done = cuda.event()

[event.record(stream) for event, stream in zip(events_begin, streams)]
for index, (image, output) in tqdm(
        enumerate(zip(images, outputs))
):
    s_index = 0 if index < 500 else index % len(streams)
    process(
        image,
        streams[s_index],
        preallocated_device_arrays[s_index], 
        output,
    )
    # Add stream dependencies
    if index == 500:
        event_done.record(streams[0])
        [event_done.wait(stream) for stream in streams[1:]]

[event.record(stream) for event, stream in zip(events_end, streams)]

[stream.synchronize() for stream in streams]
stream_elapsed_times = [eb.elapsed_time(ee)*0.001 for eb, ee in zip(events_begin, events_end)]
for index, elapsed_time in enumerate(stream_elapsed_times):
    print(f"Stream {index+1} finished after {elapsed_time:<.2f} s")


import numpy as np
from pathlib import Path

path = Path('tmp')

def generate_images_on_disk(path, n_samples, shape=(1024, 1024)):
    path.mkdir(exist_ok=True)
    for i in range(n_samples):
        array = np.random.rand(*shape).astype(np.float32)
        np.save(path / f'image{i}.npy', array)
    print(f"Generated {n_samples} random arrays with shape={shape}") 

generate_images_on_disk(path, n_samples=NUM_IMAGES)


def load(file: str):
    data = np.load(file, mmap_mode="r")
    buf = cuda.pinned_array(data.shape, dtype=data.dtype)
    np.copyto(buf, data)
    return buf


def load_and_process(file: str, *args) -> None:
    image = load(file) 
    process(image, *args)


from concurrent.futures import ThreadPoolExecutor, wait

start = time.perf_counter()
futures = []
with cuda.defer_cleanup():
    with ThreadPoolExecutor(max_workers=len(streams)) as executor:
        for index, output in tqdm(enumerate(outputs)):
            s_index = index % len(streams)
            futures.append(
                executor.submit(
                    load_and_process, 
                    f"tmp/image{index}.npy",
                    streams[s_index],
                    preallocated_device_arrays[s_index],
                    output,
                )
            )
        wait(futures)
    cuda.synchronize()
print(f"Elasped computing time: {time.perf_counter() -  start:0.2f} second")