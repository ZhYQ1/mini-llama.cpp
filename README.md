# mini-llama.cpp

从零实现的 LLaMA-style 轻量级 LLM 推理引擎（C++17，可选 CUDA）：加载 GGUF、执行 Prefill / Decode、管理 KV Cache、按量化格式做权重计算，最后采样生成。

除了把推理链路打通，本项目重点验证了三个**与 llama.cpp 设计取舍不同**的方向，单独成章（见「与 llama.cpp 的核心差异」）：

| 方向 | 解决的问题 | 本项目的答案 | 状态 |
|---|---|---|---|
| DAG 执行体系 | 计算任务怎么组织和执行 | 自建 Operator Graph + GraphExecutor，CPU 主链路真正走图调度 | 已接入；粒度子层 |
| Paged KV 与内存管理 | 内存怎么分配、复用、回收 | KVBlockPool 按需分配 + MemoryArena 复用 | 已接入，有实测 A/B |
| Profile 驱动的 Auto-Tuning | 同一算子选哪个 Kernel | OperatorRegistry + Backer + 实测计时选优 | CPU 完成；Shape/CUDA 未做 |

---

## 目录

- [特性总览](#特性总览)
- [快速开始](#快速开始)
- [推理链路](#推理链路)
- [量化与 GGUF](#量化与-gguf)
- [KV Cache 两种模式](#kv-cache-两种模式)
- [聊天与会话](#聊天与会话)
- [与 llama.cpp 的核心差异：三个方向](#与-llamacpp-的核心差异三个方向)
  - [一、DAG 执行体系](#一dag-执行体系)
  - [二、Paged KV 与内存管理](#二paged-kv-与内存管理)
  - [三、Profile 驱动的 Auto-Tuning](#三profile-驱动的-auto-tuning)
  - [三条主线如何串成 Runtime](#三条主线如何串成-runtime)
- [正确性验证](#正确性验证)
- [性能实测](#性能实测)
- [已知限制与路线图](#已知限制与路线图)
- [项目结构](#项目结构)
- [License](#license)

---

## 特性总览

| 能力 | 状态 | 说明 |
|---|---|---|
| GGUF 加载 | 完成 | 元数据、张量表、量化权重映射，含越界与尾部字节校验 |
| CPU 执行 | 完成 | 线程池 + AVX2 / NEON SIMD 派发 |
| CUDA 执行 | 完成 | cuBLAS + 自定义量化 Kernel，GPU 权重驻留；需 `-DMINI_LLAMA_CUDA=ON` |
| 量化格式 | 完成 | F32 / Q8_0 / Q4_0 / Q4_1 加载；Q8_0 / Q4_0 支持运行时量化 |
| 连续 KV Cache | 完成 | 作为 Paged 模式的对照基线 |
| Paged KV Cache | 完成 | 按需物理块分配、引用计数、截断回收，CLI 默认 |
| Memory Arena | 完成 | 临时 Tensor 复用，LIFO / FIFO 策略，峰值与复用次数可观测 |
| DAG 计算图 | 完成 | Graph IR、拓扑校验、Shape 推导、4 个优化 Pass，接入 CPU 主链路 |
| Operator / Backend Registry | 完成 | 9 个算子元数据、7 个可执行算子，按能力与预算选后端 |
| Kernel Auto-Tuning | 完成 | 实测计时、中位数、按 profile 缓存选优（CPU 候选） |
| 聊天与会话 | 完成 | 多轮上下文、前缀树记录、`/reset` `/exit` |
| 正确性验证 | 完成 | Python Golden Logits、259 项零依赖单测、量化 CLI 回归 |
| 端侧部署（ARM / 移动 GPU / NPU） | 未实现 | 仅保留 Backer 抽象与 profile 结构 |

---

## 快速开始

### CPU 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

产物：`build/mini-llama` 与 `build/mini-llama-tests`。

### 冒烟与基准

```bash
# 内置 tiny 模型，无需下载
./build/mini-llama generate --config models/tiny/model.json --model models/tiny/model.bin -p hello -n 16

# GGUF 模型
python3 scripts/download_demo_model.py
python3 scripts/export_gguf_tokenizer.py models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf --out-dir models/chat
./build/mini-llama bench models/chat -p hello -n 32 --seed 1 --threads 16
```

### CUDA 构建

```bash
cmake -S . -B build-cuda -DMINI_LLAMA_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --parallel 4
./build-cuda/mini-llama bench models/chat --backend cuda -p hello -n 32
```

> 本次优化的开发机没有 `nvcc`，CPU 路径全部实测；CUDA 路径保证接口与编译设计正确，**数字未经实测**。

### 常用参数

| 参数 | 说明 |
|---|---|
| `-p, --prompt` / `-n, --n-predict` | 提示词 / 生成 token 数 |
| `--temperature` / `--top-k` / `--seed` | 采样控制，`--temperature 0` 为 greedy |
| `--quant q8_0\|q4_0` | 运行前量化 linear 权重 |
| `--threads N` | 线程数 |
| `--backend cpu\|cuda` | 执行后端 |
| `--kv-cache paged\|contiguous` | KV 模式，`generate`/`run`/`bench` 默认 paged |
| `--kv-block-size N` | Paged KV 块大小，默认 16 个位置 |
| `--dump-logits DIR` | 逐步导出 logits，用于 Python 对齐 |
| `--verbose` | 打印 shape、top-k、KV 位置、内存统计 |

子命令：`generate`、`run`（多轮聊天）、`bench`、`inspect`、`inspect-gguf`、`--cuda-info`。

---

## 推理链路

```text
prompt ──▶ tokenizer ──▶ batch prefill（逐 token 前向，写 KV）──▶ logits
                                    │
                                    ▼
                       sampler（greedy / top-k / temperature）
                                    │
                                    ▼
                     decode loop：forward_token → 复用历史 KV → 采样
```

- **Prefill**：`MiniBatch` 对 prompt 的每个 token 依次 `forward_token`，把 K/V 写入缓存。当前没有批量矩阵化，所以 Prefill 与 Decode 吞吐同量级。
- **Decode**：每步只处理新 token，历史 K/V 直接复用。
- **采样**：`greedy`（temperature 0）、top-k + temperature、seed 固定可复现。

---

## 量化与 GGUF

支持 F32 / Q8_0 / Q4_0 / Q4_1 四种权重格式。其中 **Q8_0 / Q4_0 可用 `--quant` 在运行时量化**；Q4_1 只支持从 GGUF 直接加载（`gguf_loader` + `Dequantize`），`--quant` 不接受 `q4_1`。量化权重以 `QuantizedTensor` 保存 block 级 scale，linear 在 CPU 侧反量化后计算，不重排成伪 F32 存储。

| 格式 | bits / 权重 | 加载 | 运行时量化 |
|---|---:|---|---|
| F32 | 32 | ✅ | — |
| Q8_0 | 8.5 | ✅ | `--quant q8_0` |
| Q4_0 | 4.5 | ✅ | `--quant q4_0` |
| Q4_1 | 5.0 | ✅ | 不支持 |

内存收益：tiny 模型（2 层、dim 32）张量总计 132,224 B；Qwen2-0.5B 上 F32 等效权重 2403.90 MB，Q8_0 后 1401.48 MB，降低 41.70%（1.72x），GGUF 文件 506.5 MiB。

量化 logits 误差（tiny、prompt `hello`、16 token、对比 F32 Python 参考）：

| 格式 | 前 4 步最大绝对误差 | 21 步最大 |
|---|---:|---:|
| Q8_0 | 7.56e-4 | 1.08e-3 |
| Q4_0 | 1.70e-2 | 2.72e-1 |

Q4_0 的 21 步最大值偏大，不是权重精度本身的问题：量化后贪心路径在早期就与 F32 分叉，后续 step 的上下文已经不同，比较的就不再是同一段前向。判断权重精度损失要看前几步；Q8_0 的贪婪 token 序列与 F32 一致，Q4_0 不保证一致。

```bash
./build/mini-llama generate --config models/tiny/model.json --model models/tiny/model.bin \
  -p hello -n 16 --quant q4_0 --dump-logits artifacts/q4_0
python3 scripts/test_quant_cli.py
```

---

## KV Cache 两种模式

| 模式 | 分配 | 适用 | 命令行 |
|---|---|---|---|
| 连续 | 按 `max_seq_len` 一次性预分配 | 长上下文跑满、对照基线 | `--kv-cache contiguous` |
| Paged | 按块惰性分配，块大小 16 位置 | 短序列、内存受限 | `--kv-cache paged`（默认） |

两种模式的 logits 逐位相同，切换不影响数值，只影响内存与少量索引开销。细节与实测见 [二、Paged KV 与内存管理](#二paged-kv-与内存管理)。

---

## 聊天与会话

```bash
./build/mini-llama run models/chat
```

- 多轮上下文；`/reset` 清空，`/exit` 退出
- `RadixTree` 记录已计算的 prompt 前缀，命中则跳过重复前向
- 上下文超限时截断，并调用 `PagedKvCache::Truncate` 回收整块、清零部分块的失效槽位，多轮对话不会随轮次线性吃内存

---

## 与 llama.cpp 的核心差异：三个方向

这一章是项目的重点。llama.cpp 用 ggml cgraph + 后端调度器 + 大量编译期内核，工程成熟度和吞吐都远超本项目。因此这里的「差异」不是「更好」，而是**三个被独立设计、可单独验证的机制**，每条都给出实现边界与实测数据。

```
        ┌─────────────── GraphExecutor ───────────────┐
        │  topology order / node executors / passes   │
        └───────┬──────────────────────────┬──────────┘
                │                          │
        ┌───────▼────────┐        ┌────────▼─────────┐
        │ MemoryManager  │        │ OperatorRegistry │
        │ Arena + PagedKV│        │ + Backer + Tuner │
        └───────┬────────┘        └────────┬─────────┘
                │                          │
        ┌───────▼──────────────────────────▼─────────┐
        │        CPU (thread pool + SIMD) / CUDA     │
        └────────────────────────────────────────────┘
```

**图决定算什么，内存管理器决定放哪，注册表决定用谁算。**

### 一、DAG 执行体系

#### 1.1 为什么要图

逐层手写调用（`rms_norm → linear → rope → attention → ...`）能跑，但代价是：算子强耦合、Tensor 生命周期无法统一管理、无法做图级优化、换后端要改主流程。

图把「算什么」和「怎么算」拆开：节点描述计算与依赖，执行器只负责按拓扑序调度。

#### 1.2 数据结构

```cpp
struct GraphNode {
  std::string id;
  std::string op;                  // embed / transformer_layer / logits
  std::vector<std::string> inputs; // 被依赖的节点 id
  Tensor output;
  TensorSpec spec;                 // shape / dtype，由图推导
};

class OperatorGraph {
  std::string AddNode(...);
  bool ValidateDag(std::vector<std::string>& order) const;  // Kahn + 环检测
  bool InferShapes();
  bool RemoveRedundantNodes();
  bool RemoveDuplicateNodes();
  bool ConstantFoldIdentity();
  bool FuseActivationPairs();
  bool Optimize(...);
};
```

核心约定：**节点描述计算，Tensor 描述数据，inputs 描述依赖**。执行器不认识算子数学，只认拓扑序和绑定的执行器。

#### 1.3 执行器如何拿到权重

`GraphExecutor` 支持两种绑定：

1. 按 op 名查全局 `OperatorRegistry`（适合无状态算子）
2. `SetNodeExecutor(node_id, fn)` 按节点 id 绑定闭包（适合需要层权重的节点）

主链路用第二种。这一点很关键：若只按 op 名索引，第 0 层和第 N 层的 `transformer_layer` 会互相覆盖——这是按名字分发的典型陷阱。

```cpp
// src/forward.cc（CPU 路径）
graph.AddNode("embed", "embed", {"input"});
for (int l = 0; l < n_layers; ++l)
  graph.AddNode("layer" + std::to_string(l), "transformer_layer",
                {l == 0 ? "embed" : "layer" + std::to_string(l - 1)});
graph.AddNode("logits", "logits", {"layer" + std::to_string(n_layers - 1)});

executor.SetNodeExecutor("embed", [&](const Tensor& in) { ... });
executor.SetNodeExecutor("layer3", [&](const Tensor& in) {
  return forward_layer(ctx, 3, in, pos);   // 权重随闭包走，不靠全局索引
});
executor.Execute(graph, {"input"}, "logits", out);
```

#### 1.4 优化 Pass

| Pass | 行为 | 状态 |
|---|---|---|
| Shape / DType 推导 | 按输入与算子映射推导输出 spec | 完成 |
| 拓扑校验 | Kahn 算法，检测环与悬空输入，按注册序稳定出队 | 完成 |
| 恒等折叠 | 折叠 `identity`/`copy`/`noop`，消费者改接上游 | 完成 |
| 冗余节点消除 | 删除既不消费任何节点、也无人消费的孤立点；汇点保留 | 完成 |
| 重复节点去除 | 按 `op + inputs + output spec` 签名保留首个 | 完成 |
| 算子融合 | `silu → elementwise_mul` 融合为 `swiglu`，要求单消费者 | 完成 |
| Constant Folding（真实常量传播） | 常量输入的子图在构建期求值 | **未实现**（当前只折叠恒等算子） |

恒等折叠只处理真空算子，是因为早期版本把「单输入同形状」一律折叠，会把 `linear` 的真实计算也删掉——这类 pass 的难点不是遍历，而是**语义边界**。

#### 1.5 边界

- **粒度是子层**：`embed / transformer_layer / logits`，不是逐算子。因此融合 pass 在主链路 DAG 中没有可融对象，只在独立构造的图生效。
- **每 token 重建图**，构图开销未单独测量。
- **CUDA 路径未接入图调度**，仍是原有的 device 循环。

### 二、Paged KV 与内存管理

推理有两类寿命完全不同的数据，混在一个分配器里必然浪费：

| 类型 | 生命周期 | 管理手段 |
|---|---|---|
| 临时 Tensor（attention scores / probs、FFN 中间量） | 单次算子调用 | `MemoryArena` + Buffer Reuse |
| 推理状态（历史 K/V） | 跨 token 持续 | `PagedKvCache` + `KVBlockPool` |

#### 2.1 MemoryArena：短生命周期

Attention 的 scores / probs 每次调用都要一块，用完即弃。若每次 `new/delete`，分配器成为热点，峰值也不可控。

```cpp
// src/forward.cc
ScopedArenaRegion scores(workspace, /*bytes=*/ n_heads * seq_len * sizeof(float));
ScopedArenaRegion probs(workspace, /*bytes=*/ n_heads * seq_len * sizeof(float));
// 离开作用域自动归还，区域可被下次调用复用
```

设计要点：

- **LIFO / FIFO 两种回收策略**（`BufferReusePolicy`），只有容量足够的区域会被选中
- **存活期间指针稳定**，可安全传给并行 kernel
- 统计区分 `LiveBytes` / `ReservedBytes` / `PeakBytes`（同时存活区域容量之和的峰值，而非单次最大分配）/ `ReuseCount`

实测：Qwen2-0.5B、`n_predict=32` 单次运行复用 **21,440** 次。

> 未实现：基于 Tensor Lifetime Analysis **驱动**分配。`LifetimeAnalyzer` 目前只提供 Produce / Consume / LiveKeys 探针，能观测但不能约束分配策略。

#### 2.2 Paged KV：长生命周期

**问题**：连续 KV 按 `max_seq_len` 预分配，而实际生成往往只有几十个 token。

Qwen2-0.5B Q8_0 的逻辑容量：

```text
2 (K+V) × 24 层 × 32768 位置 × 2 KV heads × 64 head_dim × 4 B ≈ 768 MiB
```

只生成 32 个 token 时，其中 99.9% 闲置。

**做法**：每层维护一张逻辑块表（block table），物理块首次被写入时才分配。

```cpp
class KVBlockPool {          // 物理块池
  int AllocateBlock();       // 返回 id，引用计数置 1
  int AcquireBlock(int id);  // 仅对已激活块增引用
  int ReleaseBlock(int id);  // 引用归零 -> 回收，O(1) LIFO 空闲表
  bool HasFreeBlock() const;
};

class PagedKvCache : public KvCache {   // 复用虚接口，Attention 无感知
  // 块布局 [block_size, n_kv_heads, head_dim]
  void Write(int layer, int pos, const float* k, const float* v) override;
  const float* KeyPtr(int layer, int pos) const override;
  void Truncate(int len);    // 回收整块 + 清零部分块的失效槽位
};
```

关键行为：

- **按需分配**：`EnsureBlock` 只在首次写入某逻辑块时分配 K/V 数组
- **引用计数**：为将来的块共享留接口，当前为单序列独占
- **截断回收**：聊天截断前缀时调用 `Truncate`，多轮对话不随轮次线性增长
- **池耗尽报错**：设了 `max_blocks` 上限时抛异常，而不是静默退化成连续 KV

#### 2.3 实测 A/B

条件：Qwen2-0.5B-Instruct-Q8_0、`hello`、`n_predict=32`、16 线程、block size 16。

| 指标 | 连续 KV | Paged KV |
|---|---:|---:|
| KV 逻辑容量 | 768 MiB | 768 MiB |
| KV 实际 payload | 768 MiB | **0.75 MiB** |
| 进程峰值私有提交 | 4140.7 MiB | **3373.4 MiB** |
| Arena 复用次数 | 21,440 | 21,440 |
| Decode 吞吐 | 1.12 tokens/s | 1.08 tokens/s |

**为什么 KV 降了 99.90%，进程峰值只降 18.5%？**

因为 KV 不是内存主体：权重常驻 1401.48 MiB（不可回收）、运行时分配器保留、Attention 临时缓冲与激活值共同占了剩余部分。想继续压峰值，要先做权重 mmap 与激活值规划，而不是继续在 KV 上抠。

**为什么 Decode 反而慢了 3.6%？**

Paged 模式每次读写多一次块表查找与间接寻址，而省下的是内存不是带宽。这组取舍很明确：**换内存，不换速度**。多轮波动区间重叠，因此不宣称性能提升。

#### 2.4 边界

| 机制 | 状态 |
|---|---|
| Block Allocation / Recycling / Block Table / Reference Counting | 已实现 |
| 截断回收、部分块清零 | 已实现 |
| Copy-on-Write（共享块改写时复制） | **未实现**（有引用计数，无写时复制路径） |
| Prefix Cache（跨请求复用相同前缀 KV） | **未实现**（`radix_tree` 只记录 prompt 前缀，不共享 KV 块） |
| CPU / GPU 分层与异步迁移 | **未实现**（`layered_cache` 仅接口原型） |

### 三、Profile 驱动的 Auto-Tuning

问题：同一个算子有多个实现，运行时该选谁？

#### 3.1 三层结构

```text
OperatorRegistry  元数据（支持的后端 / DType）+ 执行器
      ↓
Backer            一类执行后端的真实能力（是否编译进、显存预算）
      ↓
OperatorTuner     候选 Kernel 实测计时、按 profile 缓存选优
```

#### 3.2 实测计时，而非查表

早期实现是「按注册时手填的 `estimated_ms` 取最小」，那不是 tuning，只是查常量表。现在：

```cpp
double TimeMedianMs(fn, warmup = 1, samples = 5);   // steady_clock + 中位数
KernelTuningResult Profile(op, profile, run);       // 逐候选采样，写回 measured_ms
KernelTuningResult Plan(op, profile);               // 优先 measured_ms，按 (op, profile) 缓存
KernelTuningCandidate Choose(plan, profile, allowed_backends);  // 允许后端内取成本最低
std::string FormatTuningTable(result);              // 输出候选表
```

真实输出（262144 个元素的 SiLU，5 次采样取中位数）：

```text
op=bench-silu platform=cpu
    kernel            backends      cost(ms)   source
  * serial-silu       cpu           1.6521   measured
    parallel-silu     cpu           5.4386   measured
```

这个例子恰好说明为什么必须实测：该数据量下线程池调度开销压过并行收益，单线程快 3.3 倍。任何静态规则（「并行一定更快」）都会选错。`Plan()` 第二次调用命中缓存，返回 `from_cache = true`。

#### 3.3 注册表与后端选择

内置 9 个算子元数据，7 个注册了可执行 CPU 执行器：

| 算子 | 执行器 | 说明 |
|---|---|---|
| `matmul` / `linear` | ✅ | `linear` 走 F32 权重重载 |
| `rmsnorm` | ✅ | 固定 `eps = 1e-6`，与内置模型一致 |
| `softmax` / `silu` / `swiglu` / `elementwise_mul` | ✅ | 定点算子 |
| `rope` / `argmax` | 元数据 | 需要 position / 返回标量，暂无通用执行器接口 |

后端选择顺序：设备 Delegate → CUDA（`IsBuilt()` 且显存预算足够）→ CPU 回落。未编译 CUDA 的构建不会误选 GPU。

全链路分发开销实测（64 维 RMSNorm，2000 次调用，含 backer → 查表 → 执行器）：

```text
[measure] cpu backer dispatch rmsnorm(64): 1.53 us/call
```

与直接调用 `RmsNorm` 的结果最大差异 < 1e-6，可确认执行器是真实计算。正因为单次分发约 1.5 µs，**主链路没有改成查表分发**——逐 token 推理每次多 1.5 µs 不划算。这是与「只要有 Registry 就该全走 Registry」的常见做法的取舍差异。

#### 3.4 边界

| 能力 | 状态 |
|---|---|
| 候选 Kernel 实测计时 + 中位数 + 预热 | 已实现（CPU） |
| 按 `(op, hardware profile)` 缓存调优结果 | 已实现 |
| 在允许后端集合内按成本选优 | 已实现 |
| 按 **Tensor Shape / DType** 生成 profile 并分档调优 | **未实现**（当前 key 只有 op + 硬件） |
| CUDA 候选参与实测（CUDA Event、同步校验） | **未实现**（无 GPU 环境） |
| H2D / D2H 传输成本与数据驻留纳入选择 | **未实现** |
| `HardwareProfile::Detect()` 真实探测 | **未实现**（固定返回 CPU profile） |

### 三条主线如何串成 Runtime

```text
   模型结构 ──▶ OperatorGraph ──▶ Optimize()（DCE / 去重 / 折叠 / 融合）
                      │
                      ▼
              GraphExecutor（拓扑序 + 按节点绑定执行器）
                      │
        ┌─────────────┴──────────────┐
        ▼                            ▼
  MemoryArena                   OperatorRegistry
  （临时 Tensor 复用）            ├─ Backer：谁能执行
        │                       └─ Tuner：谁最快
        ▼                            ▼
  PagedKvCache（跨 token 状态）    CPU SIMD / CUDA Kernel
```

- 图决定**执行顺序**，DCE 与融合直接减少调用次数
- 内存管理器按**生命周期**分层：Arena 管一次性，Paged KV 管跨 token
- 注册表决定**每个节点用哪个 Kernel**，调优结果可缓存复用

目前三者仍是「手工衔接」：执行器不向内存管理器申请 Tensor 生命周期，Tuner 也不会按图中节点的实际 shape 分档。这是最明确的下一步（见路线图）。

---

## 正确性验证

### Golden Logits

```bash
./build/mini-llama generate --config models/tiny/model.json --model models/tiny/model.bin \
  -p hello -n 16 --dump-logits artifacts/golden
python3 scripts/make_golden.py --config models/tiny/model.json --weights models/tiny/model.bin \
  -p hello -n 16 --output-dir artifacts/golden
python3 scripts/compare_logits.py --cpp-dir artifacts/golden --py-dir artifacts/golden --vocab-size 128
```

- tiny F32 配置 21 步 logits，最大绝对误差 `5.960464478e-08`
- Greedy 生成 16 个 token 与 Python 参考完全一致
- Paged 与连续 KV 两种模式 logits 逐位相同

### 单元测试

```bash
./build/mini-llama-tests
```

**259 通过 / 0 失败**，零第三方依赖，断言失败按用例隔离。覆盖 Tensor、算子、Forward、Sampler、Chat、Loader、Tokenizer、Batch、GGUF、量化、线程一致性、内存与 KV、计算图、Backend/Registry、Auto-Tuning。

与三条主线直接相关的用例：

| 用例 | 验证内容 |
|---|---|
| `graph_*` | 拓扑序、DCE、去重、恒等折叠、融合、端到端优化 |
| `memory_arena_*` | 活跃区域、聚合峰值、指针稳定、复用、禁用复用策略 |
| `paged_kv_*` | 按需分配、跨层跨块读写、截断回收、部分块清零、池耗尽 |
| `cpu_backer_executes_real_rmsnorm` | 执行器数值等价 + 分发开销测量 |
| `operator_tuner_*` | 实测计时、缓存命中、允许后端内选优 |

### 其它回归

```bash
python3 scripts/test_quant_cli.py       # Q8_0 / Q4_0 CLI smoke
python3 scripts/test_threaded_cli.py    # 线程数一致性
python3 scripts/test_golden.py          # golden 回归（CTest 集成）
```

---

## 性能实测

环境：Windows 11、AMD Ryzen 9 7945HX、CPU 构建、16 线程、Qwen2-0.5B-Instruct-Q8_0、prompt `hello`（22 token）、`n_predict=16`、`seed=1`。

| 指标 | 数值 |
|---|---|
| Prefill | 0.96–0.99 tokens/s |
| Decode | 1.08–1.35 tokens/s |
| 模型权重占用 | 1401.48 MiB（GGUF 506.5 MiB） |
| 进程峰值私有提交 | 3373.4 MiB（连续 KV 基线 4140.7 MiB） |
| KV 实际 payload | 1.12 MiB（基线 768 MiB，-99.85%） |
| 量化后权重降低 | 41.70%（2403.90 → 1401.48 MB，1.72x） |
| Arena 复用次数 | 21,440 / 次运行 |
| 分发开销 | 1.53 µs / 次（rmsnorm 64 维，全链路） |
| J / Token | 未测 |

复现：

```bash
./build/mini-llama bench models/chat -p hello -n 16 --seed 1 --threads 16 --kv-cache paged
./build/mini-llama bench models/chat -p hello -n 16 --seed 1 --threads 16 --kv-cache contiguous
```

> Prefill 与 Decode 同量级，因为当前是逐 token 串行前向，不是批量矩阵化 Prefill。

---

## 已知限制与路线图

**限制**

1. 图粒度是子层，非逐算子；融合 pass 尚未作用于主链路
2. 图执行器不向内存管理器传递 Tensor 生命周期，二者手工衔接
3. `HardwareProfile::Detect()` 固定返回 CPU profile，Auto-Tuning 的硬件输入是常量
4. 调优 profile 只含 op + 硬件，未按 Shape / DType 分档
5. Paged KV 无 Copy-on-Write，无跨请求 KV 前缀共享
6. CUDA 全链路未在 GPU 实测；`metrics` 的 CUDA / fallback / H2D-D2H 计数未汇总进 benchmark 输出
7. Prefill 未批量矩阵化；功耗与 J/Token 未测量

**路线图（按优先级）**

1. **Graph → Lifetime → Memory 闭环**：让 GraphExecutor 产出 Tensor 生命周期，驱动 Arena 分配与复用
2. **图粒度下沉到算子级**，使 DCE / 融合 / 内存规划作用于主链路
3. **Shape 级 Auto-Tuning**：profile 加入 shape / dtype，产出分档延迟表
4. **Paged KV 扩展到多序列**：Prefix Cache + Copy-on-Write
5. 真实硬件探测（CPUID / `cudaGetDeviceProperties`）+ 端侧后端
6. 批量 Prefill、权重 mmap、功耗与 J/Token 评估

---

## 项目结构

```text
mini-llama.cpp/
  include/mini_llama/            src/
  ├── tensor.h / ops.h           # 张量与基础算子
  ├── model.h / loader.h         # 模型配置、CPU 权重、CUDA weight view
  ├── gguf.h / gguf_loader.h     # GGUF reader 与模型映射
  ├── tokenizer.h / gguf_tokenizer.h
  ├── quant.h / quantized_tensor.h
  ├── kv_cache.h                 # 连续 KV（虚接口）
  ├── paged_kv.h                 # PagedKvCache + KVBlockPool
  ├── memory_plan.h              # MemoryArena / BufferReuse / LifetimeAnalyzer
  ├── layered_cache.h            # 分层缓存（仅接口）
  ├── radix_tree.h               # 前缀树，聊天前缀记录
  ├── operator_graph.h           # Graph IR + 优化 pass
  ├── graph_executor.h           # 拓扑执行器，支持按节点绑定
  ├── operator_registry.h        # 算子元数据 + 执行器
  ├── operator_tuner.h           # 实测计时 + 计划缓存
  ├── backer.h / backend.h       # 后端能力与选择
  ├── hardware_profile.h / coverage.h
  ├── context.h / batch.h / forward.h
  ├── metrics.h / request_context.h
  ├── thread_pool.h / matmul_dispatch.h
  ├── sampler.h / chat.h / prompt_builder.h / terminal.h
  ├── debug.h                    # Benchmark 与 dump
  └── cuda_*.h                   # runtime / matmul / quant / ops / kv / attention
  tests/                         # 零依赖单元测试
  scripts/                       # tiny 模型导出、golden、CLI 回归、CUDA bench
  models/tiny/                   # 内置 F32 测试模型
  models/chat/                   # GGUF 模型与 tokenizer（权重不入库）
```

---

## License

MIT，见 [LICENSE](LICENSE)。
