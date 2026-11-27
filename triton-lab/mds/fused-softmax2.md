
# 补充知识

## 1. software_pipeline.cu

## 2. hardware_pipeline.cu

### 2.1 序言（Prologue）：异步加载前2个Tile

```cpp
    {
        const int global_idx = block_start_idx + tid;

        if (global_idx < n_elements) {
            unsigned int smem_addr = __cvta_generic_to_shared(&smem[0][tid]);
            unsigned long long global_addr = reinterpret_cast<unsigned long long>(
                    &g_in[global_idx]);

            asm volatile(
                "cp.async.ca.shared.global [%0], [%1], 4;\n"
                :
                : "r"(smem_addr),
                  "l"(global_addr));
        }

        // Group 0
        asm volatile(
            "cp.async.commit_group;\n");
    }


    // --------------------------------------------------------
    // Tile 1 -> shared buffer 1
    // --------------------------------------------------------

    if (num_tiles > 1) {
        const int global_idx = block_start_idx + blockDim.x + tid;

        if (global_idx < n_elements) {
            unsigned int smem_addr = __cvta_generic_to_shared(&smem[1][tid]);
            unsigned long long global_addr = reinterpret_cast<unsigned long long>(
                    &g_in[global_idx]);

            asm volatile(
                "cp.async.ca.shared.global [%0], [%1], 4;\n"
                :
                : "r"(smem_addr),
                  "l"(global_addr));
        }

        // Group 1
        asm volatile(
            "cp.async.commit_group;\n");
    }
```


在正式进入循环前，流水线必须先被“填满（Warm-up）”。对于双缓冲（2 级流水线），我们需要在循环开始前**把前两块数据（Tile 0 和 Tile 1）分别通过硬件异步拷贝加载到 `smem[0]` 和 `smem[1]` 中**，这样进入循环的瞬间，前台才有数据可以计算。

这段代码的核心逻辑分为两个完全对称的步骤：

#### 2.1.1. 加载 Tile 0 到 `smem[0]` 并提交为 Group 0

```cpp
{
    const int global_idx = block_start_idx + tid;

    if (global_idx < n_elements) {
        unsigned int smem_addr = __cvta_generic_to_shared(&smem[0][tid]);
        unsigned long long global_addr = reinterpret_cast<unsigned long long>(&g_in[global_idx]);

        // 异步将 Tile 0 从全局内存直接搬到 smem[0]
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 4;\n"
            :
            : "r"(smem_addr), "l"(global_addr));
        // 将刚才发出的这一批拷贝打包为 Group 0
        asm volatile("cp.async.commit_group;\n");
    }

    
}

```

* **目标**：将整个块的第一份数据（起始索引 `block_start_idx + tid`）交给异步拷贝引擎。
* **`commit_group`**：打上标签，称之为**第 0 组**。


##### 2.1.1.1. 地址准备阶段

```cpp
        unsigned int smem_addr = __cvta_generic_to_shared(&smem[0][tid]);
        unsigned long long global_addr = reinterpret_cast<unsigned long long>(&g_in[global_idx]);

```

* **`&smem[0][tid]`**：获取目标共享内存元素的**通用指针**（Generic Pointer）。
* **`__cvta_generic_to_shared(...)`**：这是一个 CUDA 内置函数（Intrinsic），用于将通用指针转换为 **32位的共享内存专用地址偏移**。底层的 PTX 汇编指令只认这种特定地址空间里的偏移量。
* **`global_addr`**：获取全局显存（DRAM）中源数据的 64 位绝对物理/虚拟地址，并转换为 `unsigned long long` 类型，以便传递给汇编。
 

##### 2.1.1.2. 内联汇编（Inline Assembly）的核心结构

```cpp
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 4;\n"
            :
            : "r"(smem_addr), "l"(global_addr));

```

这是标准的 GCC 风格内联汇编（Extended Inline Assembly），在 CUDA 中用于直接编写 PTX（Parallel Thread Execution）底层指令。其语法结构固定为：
`asm volatile("汇编指令" : 输出操作数 : 输入操作数 : 破坏描述符);`

##### 2.1.2.3 `volatile` 关键字

告诉编译器：**不要对这段汇编代码进行任何优化、重命名或删除**。因为这是一个具有硬件副作用的异步操作，编译器如果用常规逻辑去“优化”它，会导致硬件指令错乱。

##### 2.1.2.4 PTX 指令字符串：`cp.async.ca.shared.global [%0], [%1], 4;\n`

这是 Ampere 架构（RTX 30系、A100）及更新显卡引入的硬件指令：

* **`cp.async`**：代表“异步拷贝”。它的意思是：“线程发出这个指令后，**立刻就可以去干别的**，底层的 Tensor Core / 拷贝单元会在后台默默把数据从显存搬到共享内存，不需要线程傻傻站着等。”
* **`.ca`**：全称 **Cache-All**（缓存策略提示）。表示这次全局内存读取会尽量利用 L2 缓存。
* **`.shared.global`**：指明数据流向——**目标**在共享内存（Shared），**源**在全局内存（Global）。
* **`[%0]` 与 `[%1]**`：占位符，分别对应后面的输入操作数列表中的第 0 个和第 1 个变量。
* **`4`**：拷贝的字节数（`sizeof(float)` 等于 4 字节）。意味着每个线程单次异步搬运一个单精度浮点数。

##### 2.1.2.5 输入操作数映射：`: : "r"(smem_addr), "l"(global_addr)`

这部分负责把 C++ 的变量桥接到汇编的占位符中：

* **`"r"(smem_addr)`**：将 32 位的共享内存地址 `smem_addr` 放入一个通用的 32 位寄存器（对应汇编中的 `%0`）。
* **`"l"(global_addr)`**：将 64 位的全局内存地址 `global_addr` 放入一个 64 位长整型寄存器（对应汇编中的 `%1`，在 PTX 中用 `l` 表示 64-bit integer）。

通过这种方式，硬件可以直接控制数据从 DRAM 经由高速缓存直达 Shared Memory，完全不占用寄存器文件（Register File）作为中转，从而节省了宝贵的寄存器资源并最大化了带宽。

 
#### 2.1.2. 加载 Tile 1 到 `smem[1]` 并提交为 Group 1

```cpp
if (num_tiles > 1) {
    const int global_idx = block_start_idx + blockDim.x + tid;

    if (global_idx < n_elements) {
        unsigned int smem_addr = __cvta_generic_to_shared(&smem[1][tid]);
        unsigned long long global_addr = reinterpret_cast<unsigned long long>(&g_in[global_idx]);

        // 异步将 Tile 1 从全局内存直接搬到 smem[1]
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 4;\n"
            :
            : "r"(smem_addr), "l"(global_addr));
        // 将这一批拷贝打包为 Group 1
        asm volatile("cp.async.commit_group;\n");
    }

}

```

* **安全网检查**：`if (num_tiles > 1)` 防止如果整个任务只有一个 Tile 那么短，越界去加载第二块。
* **目标**：加载第二份数据（索引偏移一个 `blockDim.x`，即 `block_start_idx + blockDim.x + tid`），存入 `smem[1]`。
* **`commit_group`**：打上标签，称之为**第 1 组**。

其它和前面基本类似。

#### 2.1.3 为什么序言必须这样写？

当这两段代码执行完毕后：

1. 后台的硬件异步引擎同时在飞（In-flight）的任务刚好是 **2 组**（Group 0 对应 `smem[0]`，Group 1 对应 `smem[1]`）。
2. 此时，代码就可以直接无缝切入主循环：先等 Group 0 完成并计算 `smem[0]`，同时在后台发起第三块数据的加载，从而完美绕过前面讨论的时序死结。

 




### 2.2 流水线循环



#### 2.2.1 状态追踪表（结合序言 Prologue）

在进入这个循环之前（Prologue 阶段）：

* **Group 0**：在飞（In-flight），目标为 $T_0 \to \text{smem}[0]$
* **Group 1**：在飞（In-flight），目标为 $T_1 \to \text{smem}[1]$
* 当前未完成的组总数：**2 个**

| 迭代轮次 | 当前计算缓冲 `cur_buf` | `wait_group 1` 动作 | 正在计算的数据 | 预取 (Prefetch) 动作 | 循环结束时在飞的 Group |
| --- | --- | --- | --- | --- | --- |
| **$t = 0$** | `smem[0]` | 强行等待 **Group 0 ($T_0$)** 完工 | 处理 $T_0$ | 发起 **Group 2** ($T_2 \to \text{smem}[0]$) | Group 1 ($T_1$), Group 2 ($T_2$) |
| **$t = 1$** | `smem[1]` | 强行等待 **Group 1 ($T_1$)** 完工 | 处理 $T_1$ | 发起 **Group 3** ($T_3 \to \text{smem}[1]$) | Group 2 ($T_2$), Group 3 ($T_3$) |
| **$t = 2$** | `smem[0]` | 强行等待 **Group 2 ($T_2$)** 完工 | 处理 $T_2$ | 发起 **Group 4** ($T_4 \to \text{smem}[0]$) | Group 3 ($T_3$), Group 4 ($T_4$) |



#### 2.2.2 四大核心步骤详细拆解

##### 2.2.2.1. `cp.async.wait_group 1;` + 第一次 `__syncthreads();`

* **`wait_group 1` 的原理**：当前有 2 个在飞的任务组（例如 $t=0$ 时是 Group 0 和 Group 1）。`wait_group 1` 告诉硬件：“**卡住线程，直到只剩 1 个组在飞**”。这意味着：
  * **最早发起的 Group 0 ($T_0$) 被强制等待完成**，数据已安稳躺在 `smem[0]` 中。
  * **较晚发起的 Group 1 ($T_1$) 继续在后台飞**，完全不需要停下来等它，实现了**访存重叠**。


* **第一次 `__syncthreads()**`：虽然当前线程知道 Group 0 完了，但必须等**块内所有线程**都到达这里，确保整个线程块都能安全去读取 `smem[0]`。

##### 2.2.2.2. 计算当前 Tile

```cpp
if (cur_global_idx < n_elements) {
    float val = smem[cur_buf][tid] * 2.0f;
    g_out[cur_global_idx] = val;
}

```

* 此时 `smem[cur_buf]`（如 $t=0$ 时的 `smem[0]`）的数据绝对是安全的。线程安全地从中读取数据、进行运算并写回全局显存。

##### 2.2.2.3. 第二次 `__syncthreads();`（防写后读 WAR 竞态）

* **这是最精妙的一步！** 为什么需要第二个同步屏障？
  * **竞态场景**：在同一个 Block 中，假如线程 A 执行速度极快，已经算完了 `smem[0]` 并冲到了步骤 4，准备向 `smem[0]` 写入 $T_2$ 的新数据；而线程 B 比较慢，**还在读取 `smem[0]` 计算 $T_0$**。
  * **屏障作用**：这第二个 `__syncthreads()` 强制要求：“**所有线程必须都消费完 `smem[cur_buf]`，谁也不许提前去覆盖它！**”彻底杜绝了 Shared Memory 的写后读（WAR）冲突。

说明：我们这个例子比较简单，因为每个位置只加载和读取自己的数据，实际通常不是这样，所以要加同步。比如我们的代码改成：

```cpp

```

##### 2.2.2.4. 预取 Tile $t+2$ 并 `commit_group;`

```cpp
const int prefetch_tile = t + 2;
// ...
unsigned int smem_addr = __cvta_generic_to_shared(&smem[cur_buf][tid]);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ...);
asm volatile("cp.async.commit_group;\n");

```

* **精准覆盖**：因为步骤 3 确保了 `smem[cur_buf]`（比如 `smem[0]`）已经全员使用完毕，现在可以极其安全地把下下轮的数据（Tile $t+2$）重新异步加载到 `smem[cur_buf]` 中。
* **`commit_group`**：生成新的任务组（如 Group 2）。此时后台又恢复成了 **2 个在飞组**（Group 1 和 Group 2），为下一轮循环的 `wait_group 1` 准备好了递推条件。


## 总结

从上面的代码可以看出，要想实现一个正确高效的流水线，需要很多的代码。很容易出错，而使用Triton，它会自动帮我们完成这些。

https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html
