#include <iostream>
#include <cuda_runtime.h>

// 1. 定义一个用于测试的 Kernel 函数
// 注意：这个 Kernel 必须是 __global__ 函数
__global__ void simpleKernel(int* data) {
    // 实际计算逻辑并不影响最大 Block 数量的查询，
    // 重要的是线程数和共享内存使用量。
    data[threadIdx.x] = blockIdx.x;
}

void get_max_blocks_per_sm(int threadsPerBlock) {
    int maxBlocks;
    
    // 假设我们使用设备 0
    int deviceId = 0;
    cudaSetDevice(deviceId);

    
    // 3. 定义共享内存的使用量 (本例中为 0)
    size_t dynamicSharedMemorySize = 0; 

    // 4. 调用 cudaOccupancyMaxActiveBlocksPerMultiprocessor
    cudaError_t error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxBlocks,            // [输出] 最大 Block 数量
        simpleKernel,          // Kernel 函数指针
        threadsPerBlock,       // 每个 Block 的线程数 (threads per block)
        dynamicSharedMemorySize// 动态共享内存使用量 (bytes)
    );

    if (error != cudaSuccess) {
        std::cerr << "Error determining max blocks per SM: " 
                  << cudaGetErrorString(error) << std::endl;
        return;
    }

    // 5. 打印结果
    std::cout << "--- Device Occupancy Query ---" << std::endl;
    std::cout << "Device ID: " << deviceId << std::endl;
    std::cout << "Threads Per Block Used: " << threadsPerBlock << std::endl;
    std::cout << "Max Active Blocks Per SM: " << maxBlocks << std::endl;
    std::cout << "------------------------------" << std::endl;
    
}

void print_device_info() {
    int deviceCount = 0;
    
    // 1. 获取系统中的 CUDA 设备数量
    cudaError_t error_id = cudaGetDeviceCount(&deviceCount);
    
    if (error_id != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(error_id) << std::endl;
        return;
    }
    
    if (deviceCount == 0) {
        std::cout << "No CUDA devices found on the system." << std::endl;
        return;
    }
    
    std::cout << "Found " << deviceCount << " CUDA devices." << std::endl;
    std::cout << "------------------------------------------------" << std::endl;
    
    // 默认情况下，CUDA 程序使用设备 0
    int currentDevice = 0;
    
    // 2. 声明 cudaDeviceProp 结构体
    cudaDeviceProp devProp;
    
    // 3. 调用 cudaGetDeviceProperties 获取设备属性
    error_id = cudaGetDeviceProperties(&devProp, currentDevice);
    
    if (error_id != cudaSuccess) {
        std::cerr << "cudaGetDeviceProperties for device " << currentDevice 
                  << " failed: " << cudaGetErrorString(error_id) << std::endl;
        return;
    }
    
    // 4. 打印关键属性
    std::cout << "Device ID: " << currentDevice << std::endl;
    std::cout << "  Name: " << devProp.name << std::endl;
    
    // 计算能力 (Compute Capability) 是 CUDA 架构版本
    std::cout << "  Compute Capability: " 
              << devProp.major << "." << devProp.minor << std::endl;
    
    // 全局内存大小 (转换为 GB)
    std::cout << "  Total Global Memory: " 
              << (devProp.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) 
              << " GB" << std::endl;
              
    std::cout << "  Total Constant Memory: " << devProp.totalConstMem / 1024.0 << " KB" << std::endl;

    // SM 数量 (Streaming Multiprocessors)
    std::cout << "  Multiprocessors (SMs): " << devProp.multiProcessorCount << std::endl;
    
    // Max threads per SM
    std::cout << "  Max Threads Per SM: " << devProp.maxThreadsPerMultiProcessor << std::endl;

    // Max threads per block
    std::cout << "  Max Threads Per Block: " << devProp.maxThreadsPerBlock << std::endl;
    
    std::cout << "  ClockRate: " << devProp.clockRate << std::endl;

    std::cout << "  Registers Per SM: " << devProp.regsPerBlock << std::endl;

    std::cout << "  Warp Size: " << devProp.warpSize << std::endl;

    std::cout << "  Shared Memory Per Block: " << devProp.sharedMemPerBlock << std::endl;

    std::cout << "  Opt-in Shared Memory per Block: " << devProp.sharedMemPerBlockOptin << std::endl;
 
    std::cout << "  Shared Memory per SM: " <<devProp.sharedMemPerMultiprocessor << std::endl;

    // Max grid size (for launching kernels)
    std::cout << "  Max Grid Size (x, y, z): (" 
              << devProp.maxGridSize[0] << ", " 
              << devProp.maxGridSize[1] << ", " 
              << devProp.maxGridSize[2] << ")" << std::endl;
    // 打印每个线程块（Block）在 x, y, z 维度上的最大线程数限制
    std::cout << "  Max Block Dimensions (x, y, z): (" 
              << devProp.maxThreadsDim[0] << ", " 
              << devProp.maxThreadsDim[1] << ", " 
              << devProp.maxThreadsDim[2] << ")" << std::endl;
}

int main(int argc, char* argv[]) {
    int threadsPerBlock = 64;
    if(argc > 1){
        threadsPerBlock = std::atoi(argv[1]);
    }
    
    print_device_info();

    std::cout << "\n####Query Max Blocks Per SM####\n";
    get_max_blocks_per_sm(threadsPerBlock);
    return 0;
}
