cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(flash-attn-cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE) 
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CUDA_FLAGS_DEBUG "-G -O0 -Xcompiler=-g,-O0")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_C_FLAGS_DEBUG "-g -O0")

set(CMAKE_CUDA_ARCHITECTURES native)


# 1. 设置 CMAKE_PREFIX_PATH 指向 LibTorch
list(PREPEND CMAKE_PREFIX_PATH "/home/lili/soft/libtorch")

# 2. 补齐系统 CUDA 库路径（解决 libnvrtc.so 查找失败）
set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda")
set(CUDAToolkit_ROOT "/usr/local/cuda")
list(APPEND CMAKE_LIBRARY_PATH "/usr/local/cuda/lib64" "/home/lili/soft/libtorch/lib")

# 3. 拦截 Caffe2 针对 nvtx3 产生的 CMake dev 警告
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)

# 4. 伪造/引导 nvtx3_dir 阻止 Caffe2 报错
set(nvtx3_dir "/usr/local/cuda/include" CACHE PATH "" FORCE)
set(nvtx3_DIR "/usr/local/cuda/include" CACHE PATH "" FORCE)

find_package(Torch REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

  

add_executable(flash-attn-no-softmax_v0_debug flash-attn-no-softmax_v0_debug.cu)
target_link_libraries(flash-attn-no-softmax_v0_debug "${TORCH_LIBRARIES}")

add_executable(flash-attn-no-softmax_v1_debug flash-attn-no-softmax_v1_debug.cu)
target_link_libraries(flash-attn-no-softmax_v1_debug "${TORCH_LIBRARIES}")

add_executable(flash-attn-no-softmax_v2_debug flash-attn-no-softmax_v2_debug.cu)
target_link_libraries(flash-attn-no-softmax_v2_debug "${TORCH_LIBRARIES}")


add_executable(softmax softmax.cpp)

add_executable(online-softmax online-softmax.cpp)

add_executable(online-softmax-mul-vec online-softmax-mul-vec.cpp)

add_executable(flash-attn_v1_debug flash-attn_v1_debug.cu)
target_link_libraries(flash-attn_v1_debug "${TORCH_LIBRARIES}")

add_executable(flash-attn_v2_debug flash-attn_v2_debug.cu)
target_link_libraries(flash-attn_v2_debug "${TORCH_LIBRARIES}")
