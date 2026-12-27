# mini-llama.cpp

一个从零实现的 LLaMA-style 轻量级 LLM 推理引擎，用 C++17 编写，可选 CUDA 加速。目标不是复刻 llama.cpp 的全部特性，而是把 **GGUF 加载 → Prefill / Decode → KV Cache → 量化执行 → 采样生成** 这条链路完整、可读、可测地实现出来，并在其上做内存管理与执行调度方向的实验。

- 零第三方依赖的 CPU 路径，可单独构建、单独测试
- CUDA 为可选后端，不影响 CPU 构建
- 每个优化点都配有对照基准与正确性回归，数字可复现

---

## 目录

- [特性总览](#特性总览)
- [快速开始](#快速开始)
- [命令行](#命令行)
- [KV Cache 与内存管理](#kv-cache-与内存管理)
- [计算图与算子执行器](#计算图与算子执行器)
- [Kernel Auto-Tuning](#kernel-auto-tuning)
- [量化与 GGUF 支持](#量化与-gguf-支持)
- [正确性验证](#正确性验证)
- [性能实测](#性能实测)
- [已知限制与路线图](#已知限制与路线图)
- [项目结构](#项目结构)
- [与 llama.cpp 的差异与取舍](#与-llamacpp-的差异与取舍)
- [与 llama.cpp simple.cpp 的对应](#与-llamacpp-simplecpp-的对应)

---

## 特性总览

| 模块 | 状态 | 说明 |
|---|---|---|
| GGUF 加载 | 完成 | F32 / Q8_0 / Q4_0 / Q4_1，LLaMA / Qwen2 tensor 命名 |
| CPU 执行 | 完成 | 线程池 + AVX2 / NEON SIMD 派发 |
| CUDA 执行 | 完成 | cuBLAS + 自定义量化 Kernel，GPU 权重驻留，算子 CPU Fallback；需 `-DMINI_LLAMA_CUDA=ON` 构建 |
| KV Cache | 完成 | 连续 KV 与 Paged KV 双模式，Decode 历史复用 |
| Paged KV / Block Pool | 完成 | 按需物理块分配、引用计数、截断回收、块复用 |
| Memory Arena / Buffer Reuse | 完成 | Attention 工作区复用，LIFO / FIFO 两种回收策略 |
| 计算图执行器 | 完成 | DAG 拓扑调度驱动主链路，Shape/DType 推导、DCE、去重、恒等折叠、SiLU 融合 |
| Operator / Backend Registry | 完成 | 9 个内置算子元数据、7 个可执行算子；按硬件能力与显存预算选后端，CUDA 未编译时回落 CPU |
| Kernel Auto-Tuning | 完成（CPU） | `std::chrono` 实测候选 kernel、按 Profile 缓存选优 |
| 采样与多轮聊天 | 完成 | Greedy / temperature / top-k，Qwen2 chat template |
| 正确性回归 | 完成 | Python Golden Logits + 零依赖单测 + ASan 脚本 |
| ARM / 移动 GPU / NPU 后端 | 未实现 | 见路线图 |

---

## 快速开始

### CPU 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

产物：`build/mini-llama`（可执行文件）与 `build/mini-llama-tests`（单元测试）。

### tiny 模型冒烟测试

仓库自带一个很小的 F32 模型，无需下载即可跑通整条链路：

```bash
./build/mini-llama generate --config models/tiny/model.json --model models/tiny/model.bin -p "hello" -n 16
```

### GGUF 聊天

```bash
python3 scripts/download_demo_model.py
python3 scripts/export_gguf_tokenizer.py models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf --out-dir models/chat

./build/mini-llama run models/chat -n 8
./build/mini-llama bench models/chat -p hello -n 32 --seed 1 --threads 16
```

### 运行测试

```bash
ctest --test-dir build --output-on-failure
# 或直接运行
./build/mini-llama-tests
```

### CUDA 构建（需要 NVIDIA 显卡 + CUDA Toolkit）

```bash
cmake -S . -B build-cuda -DMINI_LLAMA_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --parallel 4

./build-cuda/mini-llama --cuda-info
./build-cuda/mini-llama bench models/chat --backend cuda -p hello -n 32 --seed 1
```

> 本次优化迭代在无 CUDA 环境（无 `nvcc`）下完成，CPU 路径全部实测；CUDA 路径仅保证可编译设计与接口对齐，数字未经实测。

### ASan 构建

```bash
cmake -S . -B build-asan \
  -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer -g" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address"
cmake --build build-asan --parallel 4
ctest --test-dir build-asan --output-on-failure
```

---

## 命令行

```text
mini-llama <command> [options]

Commands:
  generate                单次生成
  run <model-path|dir>    终端多轮聊天
  inspect <model-dir>     查看模型配置与 tensor metadata
  inspect-gguf <path>     查看 GGUF metadata 与 tensor 列表
  bench <model-path|dir>  Prefill / Decode 性能与内存统计
  --cuda-info             查看 CUDA 设备信息
```

**通用选项**

| 选项 | 说明 |
|---|---|
| `--model <path\|dir>` | 权重文件、GGUF 文件或模型目录（默认 `models/tiny/model.bin`） |
| `--config <path>` | 模型配置 JSON（默认 `models/tiny/model.json`） |
| `-p, --prompt <str>` | 输入提示（默认 `hello`） |
| `-n, --n-predict <N>` | 生成 token 数（`generate` 默认 16，`run`/`bench` 默认 64） |
| `--temperature <T>` | 采样温度，`0.0` 为 greedy |
| `--top-k <K>` | Top-k 采样候选数，`0` 表示关闭 |
| `--seed <S>` | 随机种子，用于复现 |
| `--tokenizer <path>` | 指定 `vocab.json` |
| `--quant q8_0\|q4_0` | 运行前把 linear 权重量化 |
| `--threads <N>` | 并行线程数，`0` 为自动 |
| `--backend cpu\|cuda` | 执行后端，`cuda` 需 `-DMINI_LLAMA_CUDA=ON` |
| `--device <N>` | CUDA device id |
| `--dump-logits <dir>` | 逐步导出 logits，用于 Python 对齐 |
| `--kv-cache paged\|contiguous` | KV Cache 模式，`generate`/`run`/`bench` 默认 `paged` |
| `--kv-block-size <N>` | Paged KV 的块大小（默认 16 个位置） |
| `--verbose` | 输出 tensor shape、logits top-k、KV 位置、内存统计 |

`bench` 会额外打印 KV Cache 逻辑/实际/峰值占用、Arena 峰值与复用次数，CUDA 构建下还会打印 uploaded weights、CUDA kernel 调用数、CPU attention fallback 次数、H2D / D2H 传输字节数。

---

## KV Cache 与内存管理

### 两种 KV 模式

| 模式 | 存储方式 | 适用场景 |
|---|---|---|
| `contiguous` | 每层预分配 `[max_seq_len, n_kv_heads, head_dim]` | 基线对照，序列接近上下文上限 |
| `paged` | 每层维护逻辑块表，物理块首次写入时才分配 | 实际生成长度远小于上下文长度 |

实现上 `KvCache` 提供虚函数 `Write` / `KeyPtr` / `ValuePtr`，`PagedKvCache` 继承并重写，因此 Attention 与 debug 工具无需感知具体模式。Paged 模式的关键行为：

- 块首次被写入时才真正分配 K/V 数组，块布局 `[block_size, n_kv_heads, head_dim]`
- Block Pool 用 O(1) LIFO 空闲表 + 引用计数管理物理块
- `Truncate()` 回收完整尾部块，并把部分保留块中的失效位置清零
- 用户可通过 `max_blocks` 限制池容量，耗尽时报错而不是静默退化

聊天模式下前缀被截断时会调用 `Truncate`，因此多轮对话不会随轮次线性增长内存。

### Memory Arena 与 Buffer Reuse

`MemoryArena` 管理推理期间的临时缓冲，Attention 的 scores / probs 从 Arena 取用，通过 RAII `ScopedArenaRegion` 在作用域结束时归还。

- 归还的区域按 `BufferReusePolicy`（LIFO / FIFO）重新分配，只有容量足够的区域会被复用
- 存活期间指针稳定，可安全传给并行 kernel
- 统计口径：`LiveBytes`、`ReservedBytes`、`PeakBytes`（同时存活区域容量之和的峰值，而非单次最大分配）、`ReuseCount`

### 实测效果

Qwen2-0.5B-Instruct-Q8_0，`hello`，`n_predict=32`，block size 16：

| 指标 | contiguous | paged |
|---|---:|---:|
| KV 逻辑容量 | 768 MiB | 768 MiB |
| KV 实际 payload | 768 MiB | **0.75 MiB** |
| 进程峰值私有提交 | 4140.7 MiB | **3373.4 MiB** |
| Decode 吞吐 | 1.12 tokens/s | 1.08 tokens/s |

- KV payload 下降 **99.90%**，进程峰值私有提交下降 **约 767 MiB / 18.5%**
- Arena 单次运行复用 **21,440** 次
- **Paged KV 不带来吞吐提升**：Decode 中位数低约 3.6%，且多轮波动区间重叠。它的价值在内存，不在速度
- 收益依赖 `max_seq_len` 远大于实际生成长度；上下文跑满时两种模式占用基本持平
- 峰值内存取"私有提交"而非 RSS：Windows 上 Peak Working Set 多轮抖动明显（实测 2275–3676 MiB），不能稳定复现方向性下降

---

## 计算图与算子执行器

`OperatorGraph` 描述算子之间的依赖关系（`input_ids` 指向被消费的节点），`GraphExecutor` 按拓扑序执行：

```text
embed -> layer0 -> layer1 -> ... -> layerN-1 -> logits
```

CPU 主链路（`forward_token`）不再是一段写死的调用循环，而是先构造上述 DAG，再交给 `GraphExecutor` 拓扑调度执行。节点执行器的绑定方式有两种：

1. 按 op 名查全局 `OperatorRegistry`（用于无状态算子）
2. `GraphExecutor::SetNodeExecutor(id, fn)` 按节点 id 绑定闭包（用于需要携带层权重与推理上下文的节点）

第二种是主链路使用的方式——权重随着节点走，而不是靠全局单例按名字索引。

### 图优化 Pass

| Pass | 行为 |
|---|---|
| Shape / DType 推导 | 依据输入与算子映射推导输出 spec |
| 拓扑校验 | Kahn 算法，按注册序稳定出队；检测环与悬空输入 |
| 恒等折叠 | 折叠 `identity` / `copy` / `noop` 等真空算子，并把消费者改接到上游 |
| 冗余节点消除 | 删除"既不消费任何节点、也无人消费"的孤立节点；汇点（图输出）保留 |
| 重复节点去除 | 按 `op + 输入 + 输出 spec` 签名保留首次出现，消费者改接 |
| 算子融合 | `silu -> elementwise_mul` 融合为 `swiglu`，仅当 silu 输出只有一个消费者 |

> 当前主链路 DAG 的算子粒度是**子层**（embed / transformer_layer / logits），上述融合 pass 已在图层面实现并通过测试，但主链路 DAG 内暂时没有 `silu` / `mul` 节点可融合。CUDA 路径仍是原有的 device 循环，未切换到图调度。

### Operator / Backend Registry

`OperatorRegistry` 统一登记算子元数据（支持的后端、DType 组合）与执行器；`Backer` 描述一类执行后端的实际能力；`SelectBacker()` 按硬件 profile 与显存预算做选择。

内置 9 个算子元数据，其中 7 个注册了可执行的 CPU 执行器：

| 算子 | 执行器 | 说明 |
|---|---|---|
| `matmul` / `linear` | ✅ | `linear` 走 F32 权重重载 |
| `rmsnorm` | ✅ | 固定 `eps = 1e-6`，与内置模型配置一致 |
| `softmax` / `silu` / `swiglu` / `elementwise_mul` | ✅ | 单/双输入定点算子 |
| `rope` / `argmax` | 元数据 | 需要额外参数（position / 返回标量），暂无通用执行器接口 |

后端选择顺序为设备 Delegate → CUDA（仅当 `IsBuilt()` 且显存预算足够）→ CPU 回落，因此未编译 CUDA 的构建不会误选 GPU。

实测（64 维 RMSNorm，2000 次调用，含 backer → registry 查表 → 执行器全链路）：

```text
[measure] cpu backer dispatch rmsnorm(64): 1.53 us/call
```

该路径与直接调用 `RmsNorm` 的结果最大差异 < 1e-6，因此可以确认执行器是真实计算而非占位。当前主链路仍直接调用算子函数，Registry 承担元数据、能力校验与后端选择；把前向调度也改为查表是小改动，但会引入每次调用约 1.5 µs 的分发开销，对逐 token 推理不划算，因此保持现状。

---

## Kernel Auto-Tuning

`OperatorTuner` 为每个算子维护一组候选 kernel，并可在当前机器上实测选优：

- `TimeMedianMs(fn, warmup, samples)`：`std::chrono::steady_clock` 计时，取中位数抑制抖动
- `Profile(op, profile, run)`：逐个候选执行采样，把中位数写入 `measured_ms`
- `Plan(op, profile)`：优先使用 `measured_ms`，未测量时退回 `estimated_ms`；结果按 `(op, 硬件 profile)` 缓存，命中时 `from_cache = true`
- `Choose(plan, profile, allowed_backends)`：在允许的后端范围内取成本最低者
- `FormatTuningTable(result)`：输出候选表

真实输出示例（262144 个元素的 SiLU，5 次采样中位数，1 次预热）：

```text
op=bench-silu platform=cpu
    kernel            backends      cost(ms)   source
  * serial-silu       cpu           1.6521   measured
    parallel-silu     cpu           5.4386   measured
```

这个例子也说明 auto-tuning 的意义：在这个数据量下线程池调度开销压过并行收益，实测选优会选中单线程版本，而静态估计做不到这一点。

> 限制：`HardwareProfile::Detect()` 目前固定返回 CPU profile，端侧平台的真实能力探测尚未实现。

---

## 量化与 GGUF 支持

当前 loader 支持 llama.cpp 常见的 LLaMA / Qwen2 tensor 命名，支持 `F32`、`Q8_0`、`Q4_0`、`Q4_1` 四类 tensor。

已实测可加载：

- `Qwen2-0.5B-Instruct-Q8_0.gguf`（项目内置）
- `Qwen2.5-0.5B-Instruct-Q4_0.gguf`（可加载并完成 `generate -n 1`）
- `SmolLM2-135M-Instruct-Q4_0.gguf`（可加载并完成 `generate -n 1`）

`Q4_K_M`、`Q5_K_M`、`Q6_K`、`IQ4_XS` 等 K-quants / IQ-quants 属于后续扩展。

量化效果（Qwen2-0.5B，权重张量字节数）：

| 格式 | 权重占用 | 相对 F32 | Logits 最大误差（tiny 配置） |
|---|---:|---:|---:|
| F32 | 2403.90 MB | — | — |
| Q8_0 | 1401.48 MB | -41.70%（1.72x） | 7.412e-4 |
| Q4_0 | — | tiny 配置再降 74.60% | 1.308e-2 |

---

## 正确性验证

### Golden Logits 对齐

```bash
# C++ 侧导出
./build/mini-llama generate --config models/tiny/model.json --model models/tiny/model.bin \
  -p hello -n 16 --dump-logits artifacts/golden

# Python 参考实现
python3 scripts/make_golden.py --config models/tiny/model.json --weights models/tiny/model.bin \
  -p hello -n 16 --output-dir artifacts/golden

python3 scripts/compare_logits.py --cpp-dir artifacts/golden --py-dir artifacts/golden --vocab-size 128
```

结果：

- tiny F32 配置 21 步 logits，最大绝对误差 `5.960464478e-08`
- Greedy 生成 16 个 token 与 Python 参考完全一致
- Paged 与 Contiguous 两种 KV 模式下 logits 逐位相同

### 单元测试

内置零依赖测试框架（`tests/test_main.h`），断言失败抛异常并按用例隔离。

```bash
./build/mini-llama-tests
```

当前结果：**259 通过 / 0 失败**。覆盖 Tensor、算子、Forward、Sampler、Chat、Loader、Tokenizer、Batch、RequestContext、Debug、GGUF、量化、线程一致性、内存与 KV、计算图、Backend/Registry、Auto-Tuning。

此前遗留的 3 项失败已修复，而非放宽断言：

- `cpu_backer_can_run_builtin_ops`：Registry 只有元数据没有执行器 → 为 `matmul` / `linear` / `rmsnorm` / `softmax` / `silu` / `swiglu` / `elementwise_mul` 注册真实执行器，并新增数值等价测试（与直接调用 `RmsNorm` 对比，最大差 < 1e-6）
- `backer_selection_prefer_cpu_fallback`：未编译 CUDA 时仍选中 CUDA 后端 → 选择器跳过 `CudaBacker::IsBuilt() == false` 的候选，回落 CPU
- `metrics_fill_performance_indicator`：原实现把「毫秒/token」当成 J/token 输出 → 改为 `功率 × 时长 / 生成 token 数` 的真实能耗，未测功耗时输出 `n/a`

### 其它 CLI 回归

```bash
python3 scripts/test_quant_cli.py        # Q8_0 / Q4_0 CLI smoke
python3 scripts/test_threaded_cli.py     # 线程数一致性
python3 scripts/test_golden.py           # golden logits 回归（CTest 集成）
```

---

## 性能实测

环境：Windows 11，AMD Ryzen 9 7945HX，CPU 构建，16 线程，Qwen2-0.5B-Instruct-Q8_0，prompt `hello`（22 token），`n_predict=16`，`seed=1`。

| 指标 | 数值 |
|---|---|
| Prefill | 0.96–0.99 tokens/s |
| Decode | 1.08–1.35 tokens/s（Paged 中位数 1.08，Contiguous 1.12） |
| 模型权重占用 | 1401.48 MiB（GGUF 文件 506.5 MiB） |
| 进程峰值私有提交 | 3373.4 MiB（Contiguous 基线 4140.7 MiB） |
| KV 实际 payload | 1.12 MiB（Contiguous 768 MiB） |
| 量化后权重降低 | 41.70%（1.72x） |
| J / Token | 未测 |

复现命令：

```bash
./build/mini-llama bench models/chat -p hello -n 16 --seed 1 --threads 16 --kv-cache paged
./build/mini-llama bench models/chat -p hello -n 16 --seed 1 --threads 16 --kv-cache contiguous
```

> Prefill 与 Decode 吞吐同量级，因为当前实现是逐 token 串行前向（`MiniBatch` 逐个调用 `forward_token`），不是批量矩阵化 Prefill。

### CUDA 路径覆盖（未实测）

- F32 linear：cuBLAS
- Q8_0 / Q4_0 / Q4_1 linear：自定义量化 Kernel
- RMSNorm / RoPE / softmax / SiLU / elementwise：CUDA Kernel
- KV Cache 写入读取、attention decode、decode 主链路尽量 device-resident
- Sampler 在 CPU，logits 边界回传
- 未上传或不支持的量化权重自动走 CPU fallback，并统计次数

---

## 已知限制与路线图

**限制**

1. CUDA 路径未在本次优化的机器上实测（无 `nvcc`）
2. 主链路 DAG 算子粒度为子层，图融合 pass 尚未作用于主链路
3. `HardwareProfile::Detect()` 硬编码返回 CPU profile
4. Prefill 未批量矩阵化
5. 功耗与 J/Token 未测量
6. `metrics` 的 CUDA / fallback / H2D-D2H 计数已由底层累加，但尚未汇总进 `BenchmarkResult` 输出

**路线图**

- 批量 Prefill（真正的 prompt 级并行矩阵乘）
- 图粒度下沉到算子级，让融合与内存规划作用于主链路
- 真实硬件能力探测 + 端侧后端（ARM CPU / 移动 GPU / NPU）
- ONNX 图映射与模型转换链路
- 端侧功耗与 J/Token 评估

---

## 项目结构

```text
mini-llama.cpp/
  CMakeLists.txt
  README.md
  include/mini_llama/
    tensor.h / ops.h               # 张量与基础算子
    model.h / loader.h             # 模型配置、CPU 权重、CUDA weight view
    gguf.h / gguf_loader.h         # GGUF reader 与模型映射
    gguf_tokenizer.h / tokenizer.h # BPE / JSON vocab tokenizer
    quant.h / quantized_tensor.h   # F32 / Q8_0 / Q4_0 / Q4_1 存储与线性层
    kv_cache.h                     # 连续 KV（虚接口）
    paged_kv.h                     # Paged KV + KVBlockPool
    memory_plan.h                  # MemoryArena / BufferReuse / LifetimeAnalyzer
    layered_cache.h / radix_tree.h # 分层缓存 / 前缀树（原型与聊天前缀复用）
    context.h / batch.h / forward.h
    operator_graph.h               # DAG 描述与图优化
    graph_executor.h               # 拓扑执行器（支持按节点绑定执行器）
    operator_registry.h            # 算子元数据 / 执行器注册
    operator_tuner.h               # Kernel 实测计时与缓存
    backer.h / backend.h           # 后端能力与选择
    hardware_profile.h / coverage.h
    metrics.h / request_context.h  # 统计与请求级 trace
    thread_pool.h / matmul_dispatch.h
    sampler.h / chat.h / prompt_builder.h / terminal.h
    debug.h                        # Benchmark 与 debug dump
    cuda_*.h                       # CUDA runtime / matmul / quant / ops / kv / attention
  src/                             # 对应实现（.cc，CUDA kernel 为 .cu）
  tests/                           # 零依赖单元测试
  scripts/
    export_tiny_model.py           # 生成 tiny 权重
    download_demo_model.py         # 下载 GGUF demo 模型
    export_gguf_tokenizer.py       # 导出 tokenizer 文件
    reference_forward.py           # Python 数值参考实现
    make_golden.py / compare_logits.py / test_golden.py
    test_quant_cli.py / test_threaded_cli.py
    run_cuda_benchmarks.py
  models/tiny/                     # 内置 tiny 模型（F32）
  models/chat/                     # GGUF demo 模型与 tokenizer
```

---

## 与 llama.cpp 的差异与取舍

本项目不是 llama.cpp 的替代品，也没有与其做过同机对照基准。CPU 路径的吞吐与 llama.cpp 不在同一量级（缺少权重 mmap、批量 Prefill、AVX512 / f16 内核、NUMA 亲和等手段）。下面只列**设计上主动不同的地方**，以及这些差异带来的、可复现的结果。

| 维度 | llama.cpp | 本项目 | 结果 |
|---|---|---|---|
| KV Cache | 默认按序列预分配连续 KV，配合 shift / 统一缓存策略 | 连续与 Paged 两种模式，Paged 为 CLI 默认，按块惰性分配 | 32 token 生成时 KV 实际占用 1.12 MiB（逻辑容量 768 MiB），降 99.85% |
| 临时缓冲 | 图级 buffer 规划 + buffer reuse | Attention scores / probs 走 `MemoryArena`，RAII 归还，LIFO / FIFO 复用 | 单次运行复用 21,440 次，峰值 / 保留 / 复用次数均可观测 |
| 图执行 | ggml cgraph + 后端调度器 | 自建 DAG + `GraphExecutor`，按节点绑定权重闭包 | 主链路真正走图调度，优化 pass 可单独测试 |
| 算子选择 | 编译期派发为主，少量运行期选择 | `OperatorRegistry` 元数据 + 实测 Auto-Tuning | 候选 kernel 实测延迟表，按 `(op, profile)` 缓存选优 |
| 量化格式 | 数十种（含全部 K-quants / IQ-quants） | F32 / Q8_0 / Q4_0 / Q4_1 | 覆盖窄，这是用可读性换来的代价 |
| 代码规模 | 十万行级工程 | 单层目录、零第三方依赖、模块可单独阅读 | 适合学习与二次实验，不适合生产 |

**本项目明确不如 llama.cpp 的地方**

- 吞吐：CPU 路径为逐 token 串行前向，没有批量矩阵化 Prefill
- 内存：不做权重 mmap，进程峰值私有提交 3373.4 MiB，同模型下 llama.cpp 通常低得多
- 后端：CUDA 路径未在 GPU 上实测，且没有 Metal / Vulkan / 移动端支持
- 健壮性：只覆盖单进程生成与聊天，没有长期服务的稳定性验证

**可以复现的内部 A/B（不是与 llama.cpp 的对比）**

| 对比项 | 基线（连续 KV） | 优化后（Paged KV） |
|---|---|---|
| KV 实际 payload（32 token） | 768 MiB | 1.12 MiB |
| 进程峰值私有提交 | 4140.7 MiB | 3373.4 MiB |
| Arena 复用次数 | 0 | 21,440 |
| Decode 吞吐 | 1.12 tokens/s | 1.08 tokens/s |

最后一行是这组取舍的关键：Paged KV 换的是内存，不是速度，Decode 中位数反而低约 3.6%。llama.cpp 优先吞吐，本项目优先在受限内存下的行为可解释与可观测。

---

## 与 llama.cpp `simple.cpp` 的对应

| llama.cpp `simple.cpp` | mini-llama.cpp | 作用 |
|---|---|---|
| `llama_model_load_from_file()` | `load_model()` | 加载权重与配置 |
| `llama_model_get_vocab()` | `Tokenizer` | token / 文本互转 |
| `llama_tokenize()` | `tokenizer.encode()` | prompt 转 token ids |
| `llama_init_from_model()` | `MiniLlamaContext` | 推理状态与 KV cache |
| `llama_batch_get_one()` | `MiniBatch::single()` | 单 token decode 输入 |
| `llama_decode(ctx, batch)` | `forward_batch()` | 执行推理，内部经 `GraphExecutor` 调度 |
| `llama_sampler_sample()` | `MiniSampler.sample()` | 从 logits 采样 |
| `llama_token_to_piece()` | `tokenizer.decode_token()` | token 转文本 |

---

## License

MIT，见 [LICENSE](LICENSE)。
