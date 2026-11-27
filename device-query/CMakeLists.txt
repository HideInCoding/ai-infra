cmake_minimum_required(VERSION 3.20.0)


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE) 
set(CMAKE_CUDA_STANDARD 11)

set(CMAKE_CUDA_FLAGS_DEBUG "-Xcompiler=-g -O0 -G")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_C_FLAGS_DEBUG "-g -O0")

project(device_query VERSION 0.1.0 LANGUAGES CUDA CXX C)
set(CMAKE_CXX_STANDARD 20)
 

add_executable(device_query main.cu)



set_target_properties(device_query PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
