from collections.abc import Iterator
import argparse
import math
import time
from numba import cuda
import numpy as np
from tqdm import tqdm

# 全局常量配置
BLUR_SIZE = 15

SOBEL_X = np.array(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    dtype=np.float32,
)
SOBEL_Y = np.array(
    [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
    dtype=np.float32,
)


@cuda.jit
def average_filter_kernel(
    gray_image,
    blurred_image,
) -> None:
  x, y = cuda.grid(2)
  if x < gray_image.shape[1] and y < gray_image.shape[0]:
    sum_val = 0.0
    for dy in range(-BLUR_SIZE, BLUR_SIZE + 1):
      y_idx = y + dy
      for dx in range(-BLUR_SIZE, BLUR_SIZE + 1):
        x_idx = x + dx
        if (
            0 <= x_idx < gray_image.shape[1]
            and 0 <= y_idx < gray_image.shape[0]
        ):
          sum_val += gray_image[y_idx, x_idx]
    blurred_image[y, x] = sum_val / (2 * BLUR_SIZE + 1) ** 2


@cuda.jit
def sobel_edge_detection_kernel(
    gray_image,
    edge_image,
) -> None:
  x, y = cuda.grid(2)
  if x < gray_image.shape[1] and y < gray_image.shape[0]:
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
    num_images: int = 1,
    shape: tuple[int, int] = (1024, 1024),
    dtype=np.float32,
    pinned_memory: bool = True,
) -> Iterator:
  empty = cuda.pinned_array if pinned_memory else np.empty
  rng = np.random.default_rng()
  for _ in range(num_images):
    buf = empty(shape, dtype=dtype)  # type: ignore
    rng.random(buf.shape, dtype=buf.dtype, out=buf)
    yield buf


def process_multi_stream(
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


def process_non_pipeline_stream(
    image,
    preallocated_device_arrays,
    output,
    stream,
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


def main() -> None:
  parser = argparse.ArgumentParser(
      description="CUDA Image Processing Pipeline Benchmark"
  )
  parser.add_argument(
      "--num_images", type=int, default=2000, help="Number of images to process"
  )
  parser.add_argument(
      "--num_streams", type=int, default=4, help="Number of CUDA streams"
  )
  parser.add_argument(
      "--image_height", type=int, default=1024, help="Image height"
  )
  parser.add_argument(
      "--image_width", type=int, default=1024, help="Image width"
  )
  args = parser.parse_args()

  num_images = args.num_images
  num_streams = args.num_streams
  image_shape = (args.image_height, args.image_width)

  print(
      f"配置参数 -> num_images: {num_images}, num_streams: {num_streams},"
      f" image_shape: {image_shape}"
  )
  print(f"正在生成单张基准测试大图，分辨率: {image_shape}...")

  single_image = next(
      generate_images(num_images=1, shape=image_shape, pinned_memory=True)
  )

  images = [single_image for _ in range(num_images)]
  single_output = cuda.pinned_array(single_image.shape, dtype=single_image.dtype)
  outputs = [single_output for _ in range(num_images)]

  shape, dtype = single_image.shape, single_image.dtype

  # ==================== 0. GPU 预热 (Warm-up) ====================
  print("\n正在进行 GPU 内核与显存预热 (Warm-up)...")
  warmup_stream = cuda.stream()
  warmup_d1 = cuda.device_array(shape, dtype=dtype, stream=warmup_stream)
  warmup_d2 = cuda.device_array(shape, dtype=dtype, stream=warmup_stream)
  
  # 空跑一次以触发 JIT 编译和 CUDA 上下文初始化
  process_multi_stream(
      single_image,
      warmup_stream,
      (warmup_d1, warmup_d2),
      single_output,
  )
  warmup_stream.synchronize()
  print("预热完成！")

  # ==================== 1. 多流流水线测试 ====================
  print("\n开始多流流水线测试...")
  streams = [cuda.stream() for _ in range(num_streams)]
  preallocated_device_arrays = [
      (
          cuda.device_array(shape, dtype=dtype, stream=stream),
          cuda.device_array(shape, dtype=dtype, stream=stream),
      )
      for stream in streams
  ]

  start_time = time.perf_counter()

  for index, (image, output) in enumerate(tqdm(zip(images, outputs))):
    stream_index = index % len(streams)
    process_multi_stream(
        image,
        streams[stream_index],
        preallocated_device_arrays[stream_index],
        output,
    )

  for stream in streams:
    stream.synchronize()

  end_time = time.perf_counter()
  elapsed_time = end_time - start_time
  print(f"多流流水线总耗时: {elapsed_time:.4f} 秒")

  # ==================== 2. 非流水线（单流串行）测试 ====================
  print("\n开始非流水线（单流串行）测试...")
  non_pipeline_stream = cuda.stream()
  d_non_pipe_1 = cuda.device_array(
      shape, dtype=dtype, stream=non_pipeline_stream
  )
  d_non_pipe_2 = cuda.device_array(
      shape, dtype=dtype, stream=non_pipeline_stream
  )

  start_time_non_pipeline = time.perf_counter()

  for image, output in tqdm(zip(images, outputs), total=len(images)):
    process_non_pipeline_stream(
        image,
        (d_non_pipe_1, d_non_pipe_2),
        output,
        non_pipeline_stream,
    )

  non_pipeline_stream.synchronize()

  end_time_non_pipeline = time.perf_counter()
  elapsed_time_non_pipeline = end_time_non_pipeline - start_time_non_pipeline
  print(f"非流水线（单流串行）总耗时: {elapsed_time_non_pipeline:.4f} 秒")


if __name__ == "__main__":
  main()