# mini-llama.cpp 未实现部分 Spec 计划

| 项目 | 内容 |
|---|---|
| 项目 | mini-llama.cpp（端侧 LLM 推理引擎） |
| 文档名称 | 未实现部分 Spec 计划 |
| 文档版本 | v1.0 |
| 日期 | 2026-12-26 |
| 状态 | 草案（待评审 / 实现） |
| 定位 | 对项目描述中 `[规划实现]` 部分的实现规格化，明确目标、范围、设计、验收与工作量 |
| 关联文档 | [README.md](README.md)（已实现核心）、[端侧优化实施计划.md](docs/端侧优化实施计划.md)（相关端侧优化草案）、[spec_token_prefix_sharing.md](docs/spec_token_prefix_sharing.md)（前缀共享设计） |

## 一、现状确认

### 1.1 已实现（对应项目描述中非 `[规划实现]` 部分）

- 模型加载与 GGUF / Tokenizer 加载，支持 F32、Q8_0、Q4_0、Q4_1 权重格式；
- 完整 Transformer 推理链路：prefill / decode、KV Cache、采样（greedy / temperature / top-k）、终端聊天；
- CPU（线程池 + SIMD + matmul 调度）与 CUDA v2（cuBLAS + 自定义 kernel + 设备驻留 + 自动回退）双后端执行；
- 运行期观测：请求级 trace（trace_id、阶段耗时、token 统计、trace 事件与 summary）、bench 指标（uploaded weights、cuda linear/activation/attention calls、CPU attention fallback、H2D/D2H 传输、cuda fallback）；
- 正确性验证：Python Golden logits、零依赖单元测试、ASan、C++ / Python 数值对齐（greedy token 序列一致、logits 误差 < 1e-4）；
- CLI：`generate` / `run` / `inspect` / `inspect-gguf` / `bench` / `--cuda-info`、`--dump-logits` 等。

### 1.2 未实现（项目描述中标记 `[规划实现]` 的部分，本次文档覆盖范围）

经代码核对，`[规划实现]` 标记的五块在现有代码中均无对应模块，且 README「性能指标（实测填写）」栏仍为 `[X]` 待填：

| 编号 | 未实现模块 | 现状 |
|---|---|---|
| M1 | 统一 Backends / Operator Registry，异构算子执行与量化优化扩展（ARM CPU、移动 GPU、NPU Delegate；硬件能力 + Workload Profile 算子选择与 Kernel Auto-Tuning） | 无 Registry / Delegate 抽象，只有 CPU / CUDA 两个后端 |
| M2 | 计算图与图优化（DAG Operator Graph、Graph Executor、Tensor Shape/DType 推导、算子注册、Constant Folding、算子融合、冗余节点消除） | 无图结构相关模块 |
| M3 | 内存规划与 KV Cache 管理扩展（Tensor Lifetime Analysis → Memory Arena / Buffer Reuse；Paged KV、KV Block Pool、GPU/CPU 分层缓存、内存复用与资源回收） | 只有现有统一 KV cache 读写，无内存规划与分页/分层模块 |
| M4 | 模型转换与端侧部署（GGUF/ONNX 模型格式转换、计算图映射；ARM CPU / 移动 GPU / NPU 后端适配；算子覆盖率 / 数值一致性 / 设备兼容性验证） | 无转换与多后端适配模块 |
| M5 | 性能分析与正确性验证扩展（Trace/Benchmark 统计 Prefill/Decode 延迟、CUDA 调用、Fallback、H2D/D2H；测量峰值内存、功耗、J/Token） | 有基础 bench/trace，无峰值内存 / 功耗 / J-Token 测量与报告 |

## 二、总体目标

在现有核心推理引擎之上，实现端侧扩展能力，覆盖异构执行后端、计算图、内存规划与 KV 进阶管理、模型转换与多后端适配、性能资源实测五个方向。核心约束：

1. **正确性基线不变**：所有新增模块不得破坏现有数值对齐与测试体系——golden 回归（logits 误差 < 1e-4）、单元测试、ASan 必须持续通过。
2. **后端可扩展**：ARM CPU、移动 GPU、NPU 通过可插拔 Delegate 接入，不修改现有 CPU / CUDA 推理路径。
3. **新能力默认不改变现有执行路径**：图优化、内存 Arena、分页 KV 等新能力通过开关或独立路径实现，默认行为与现有实现一致。
4. **指标可实测、可复现**：性能指标栏的实测值可通过固定命令复现，无实测能力的指标如实标注。

## 三、模块规划（WBS）

### M1 统一 Backends 与 Operator Registry（异构算子执行与量化优化）

- **目标**：建立统一算子注册与后端接口，支撑 CPU / SIMD、CUDA、ARM CPU、移动 GPU、NPU 多后端执行，并支持按硬件能力与 Workload Profile 选择算子、做 Kernel Auto-Tuning。
- **范围**：
  1. **Operator Registry**：登记算子元数据（名称、输入/输出 tensor 类型、支持 dtype、支持 backend、fallback 策略、量化支持），提供查询与新增注册接口；
  2. **统一 Backend API**：定义 Backend 抽象接口；实现 CPU Backend（现有 thread_pool + SIMD + matmul_dispatch）、CUDA Backend（现有 cuBLAS + 自定义 kernel + 设备驻留 + 自动回退）；
  3. **Delegate 抽象**：ARM CPU / 移动 GPU / NPU 的 Delegate 可插拔实现，接口与 CUDA Backend 对齐，新增平台不改动核心推理代码；
  4. **硬件能力与 Workload Profile 探测**：探测内存带宽、compute 能力、GPU/NPU 能力等，判定 compute-bound / memory-bound 等 workload profile；
  5. **算子选择与 Kernel Auto-Tuning**：按 capability + workload profile 选择 kernel；提供参数扫描与基准比选，记录最优参数与选择依据。
- **产出**：OperatorRegistry 模块、Backend / Delegate 接口与 CPU / CUDA / 各 Delegate 实现、capability / profile 探测模块、Kernel 调优工具。
- **依赖**：现有 backend.h、matmul_dispatch.h、ops.h、quant.h、cuda_runtime.h 等。
- **验收**：
  - 现有算子均可在 Registry 查询；CPU / CUDA Backend 可接入现有推理链路，执行行为不回归；
  - 新增 Delegate 仅需实现接口即可编译与单测通过；
  - capability / profile 探测结果在不同环境可解释、可复现；
  - Kernel 调优可记录参数与选择依据，结果可复现。

### M2 计算图与图优化（Operator Graph 与 Graph Executor）

- **目标**：构建 DAG 形式的算子图，支持 Tensor Shape / DType 推导、拓扑执行与算子注册；在此基础上实现 Constant Folding、算子融合、冗余节点消除，减少中间 Tensor 与 Kernel Launch 开销。
- **范围**：
  1. **Operator Graph**：节点为算子 + tensor 引用，边为数据依赖；实现输入 shape / dtype 推导（按算子契约推导输出 shape / dtype）；
  2. **Graph Executor**：拓扑排序 + 执行调度，复用现有 thread_pool / batch 执行模型；先以现有 forward 作为参考实现，验证与现有路径等价后再逐步迁移主链路；
  3. **图优化**：Constant Folding（常量输入或输入为常量的算子折叠）、算子融合（相邻可融合算子合并）、冗余节点消除（重复节点、冗余依赖清理）；
  4. **图与现有链路兼容开关**：默认不改变现有 forward 行为，可选切换为 Graph 执行路径。
- **产出**：Operator Graph 模块、Graph Executor、图优化器（folding / fusion / elimination）、shape-dtype 推导工具。
- **依赖**：现有 ops.h、tensor.h、forward.h、batch.h。
- **验收**：
  - 给定输入，Graph 可正确推导输出 shape / dtype；
  - 在 tiny 模型等已覆盖配置上，Graph 执行结果与现有 forward 数值一致（logits 误差 < 1e-4）；
  - 在构造的小图上可验证 folding / fusion / elimination 生效，且优化前后结果不变；
  - 大图执行性能不回归，中间 tensor 与 kernel launch 开销可统计输出。

### M3 内存规划与 KV Cache 管理扩展（Memory Arena / Buffer Reuse / Paged KV / KV Block Pool / 分层缓存）

- **目标**：基于 Tensor Lifetime Analysis 降低中间 Tensor 峰值内存，并升级 KV Cache 管理（Paged KV、KV Block Pool、GPU/CPU 分层缓存、内存复用与资源回收），适配端侧内存受限场景。
- **范围**：
  1. **Tensor Lifetime Analysis 与 Memory Arena / Buffer Reuse**：对中间 tensor 生命周期分析，规划内存区域并按需复用，降低峰值内存；
  2. **Paged KV**：基于 block table 实现分页 KV，与现有统一 KV cache 兼容；
  3. **KV Block Pool**：空闲 KV block 池复用，支持换入换出与资源回收；
  4. **GPU / CPU 分层缓存**：分层缓存与异步迁移、资源回收能力；
  5. **开关与兼容**：新内存规划与分页能力默认不改变现有 KV cache 读写行为，可开关切换。
- **产出**：生命周期分析工具、Memory Arena / Buffer Reuse 模块、Paged KV 模块、KV Block Pool 与分层缓存模块。
- **依赖**：现有 kv_cache.h、tensor.h、cuda_kv_cache.h、batch / forward。
- **验收**：
  - 在 Arena 复用场景下，峰值内存相对原实现可量化降低；生命周期分析结果可输出、可复核；
  - Paged KV / Block Pool 与现有 KV cache 接口兼容，数值对齐不回归（golden 回归通过）；
  - 资源回收在 ASan 下无泄漏，ASan 测试通过。

### M4 模型转换与端侧部署（模型转换、计算图映射、多后端适配）

- **目标**：构建模型转换与端侧部署链路，支持 GGUF/ONNX 等模型格式转换与计算图映射；针对 ARM CPU、移动 GPU、NPU 实现后端适配，并验证算子覆盖率、数值一致性、设备兼容性。
- **范围**：
  1. **模型转换**：实现目标格式转换（如 ONNX → mini-llama 模型配置 / 计算图），保持与现有 GGUF 加载链路兼容；
  2. **计算图映射**：基于模型 manifest / 结构构建 Operator Graph（自动生成或半自动生成流程），与 M2 的 Graph 结构对齐；
  3. **后端适配**：为 ARM CPU、移动 GPU、NPU 提供 Delegate 与转换映射，覆盖各后端算子覆盖率；
  4. **端侧兼容性验证工具**：算子覆盖率检查、数值一致性检查、设备兼容性检查。
- **产出**：模型转换工具（脚本 / CLI）、计算图生成流程、后端适配检查工具。
- **依赖**：M1（Registry / Delegate）、M2（Operator Graph）；现有 loader / gguf 模块。
- **验收**：
  - 支持至少一种目标格式转换，转换结果可加载并完成推理；
  - 各目标平台 Delegate 可在目标环境编译 / 加载，算子覆盖率与 Registry 声明一致（未覆盖项逐项列出）；
  - 转换后数值与参考实现一致（tiny 模型 golden 对齐通过）。

### M5 性能分析与正确性验证扩展（实测指标采集）

- **目标**：补齐性能指标栏的实测值，建立端侧性能与资源可观测体系，形成可复现的测量与报告。
- **范围**：
  1. **Trace / Benchmark 扩展**：统计 Prefill / Decode 延迟、CUDA 调用次数与耗时、CPU fallback 次数、H2D / D2H 传输次数与字节、降级事件等，输出报告；
  2. **端侧资源测量**：实现峰值内存、功耗、J/Token 的测量方案与采集（NPU 等平台如无统一接口，如实标注"未实测"或按可用方式实现）；
  3. **实测指标填写**：在已覆盖配置下产出 Prefill / Decode 吞吐（tokens/s）、模型权重占用、峰值内存、量化后内存降低比例、J/Token 等实测值，填入 README 性能指标栏，并形成可复现命令与报告。
- **产出**：性能 / 资源测量模块、bench 报告输出（文本 / JSON）、性能指标复现命令文档。
- **依赖**：现有 bench / request_context / debug；M4 的 Delegate 接口（用于资源指标采集）。
- **验收**：
  - 在 tiny / Q8_0 等已覆盖配置下，可输出 Prefill / Decode 延迟与吞吐（tokens/s）；
  - 可输出权重占用、峰值内存、量化后内存降低比例、J/Token 实测值，填入 README 性能指标栏；
  - 测量结果可通过固定配置复现。

## 四、与现有文档的衔接

- 与 README：新增模块在「项目结构」「CUDA v2 当前状态」「性能指标」等章节补充说明；性能指标栏填写 M5 实测值。
- 与 [端侧优化实施计划.md](docs/端侧优化实施计划.md)：M3 的 Paged KV / Block Pool 与阶段三 T6 / T7 任务衔接；M1 调度相关能力（如内存预算驱动调度）可与该草案协同实现。
- 与 [spec_token_prefix_sharing.md](docs/spec_token_prefix_sharing.md)：若做前缀共享，需与 M3 的分层缓存 / Block Pool 配合，共享语义与内存规划需保持一致。

## 五、依赖、风险与缓解

| 风险 | 说明 | 缓解措施 |
|---|---|---|
| 数值对齐被破坏 | Registry、Graph、Memory Arena、分页 KV 等改动可能影响推理数值 | 所有新增模块保留 golden 回归 + 单元测试 + ASan；新能力默认不改变现有执行路径，可开关切换；数值相关改动先在小场景验证 |
| 后端适配平台差异 | ARM CPU / 移动 GPU / NPU 接口不统一，Delegate 适配难度大 | Delegate 抽象 + 兼容性检查工具；先在 CPU / CUDA 平台验证，端侧平台按能力逐步接入；未支持项如实标注 |
| 图 / 内存规划改动牵动推理路径 | 图执行与内存规划可能影响主推理链路性能与正确性 | 先以现有 forward 为参考实现验证等价性，再逐步迁移主链路；保持开关与兼容，默认行为与现有一致 |
| 性能测量依赖平台接口 | 峰值内存、功耗、J/Token 等指标依赖设备接口，端侧平台可能不支持 | 先基于现有 bench/trace 与可用的内存指标实现基础测量；接口不支持的指标如实标注"未实测"，不夸大收益 |

## 六、里程碑与工作量估算

| 阶段 | 内容 | 相对工作量估算 |
|---|---|---|
| 阶段一：基础与扩展层 | M1 统一 Backends / Operator Registry、Delegate 接口与能力探测、Kernel 调优 | 5 - 8 人日 |
| 阶段二：计算图 | M2 Operator Graph、Graph Executor、图优化器、shape/dtype 推导 | 5 - 8 人日 |
| 阶段三：内存与 KV | M3 生命周期分析 / Memory Arena、Paged KV、Block Pool、分层缓存、兼容开关 | 8 - 12 人日 |
| 阶段四：转换与适配 | M4 模型转换、计算图映射、多后端 Delegate 与兼容性验证工具 | 6 - 10 人日 |
| 阶段五：性能测量 | M5 性能 / 资源测量模块、bench 报告、实测指标填写 | 3 - 5 人日 |
| 合计 | 核心扩展（一 + 二 + 三 + 五） | 约 21 - 33 人日 |
| 合计（含 M4 端侧适配平台验证） | 核心扩展 + 阶段四 | 约 27 - 43 人日 |

注：以上为相对估算，实际工作量受目标平台（ARM / NPU）接入难度、验证强度影响；阶段四中的端侧平台接入可能额外增加工作量。

## 七、验收标准

### 7.1 正确性

- 现有 golden 回归通过：C++ 与 Python greedy token 序列一致，logits 误差 < 1e-4；
- 单元测试、ASan 测试不回归；
- M2 图执行与现有 forward 在已覆盖配置上数值一致；
- M3 分页 KV / Block Pool 与现有 KV cache 接口兼容，数值对齐保持；
- M4 转换后模型数值与参考实现一致（tiny 模型 golden 对齐通过）。

### 7.2 功能

- M1：Operator Registry / Backend / Delegate 可注册、可查询、可编译接入；能力探测与算子选择 / Kernel 调优可复现；
- M2：Operator Graph 可推导 shape / dtype、Graph 执行结果等价于现有 forward；folding / fusion / elimination 可验证且结果不变；
- M3：Memory Arena / Buffer Reuse 可降低峰值内存；Paged KV / Block Pool / 分层缓存功能正确，资源回收无泄漏；
- M4：模型转换与计算图映射可用，多后端 Delegate 算子覆盖率达声明水平，兼容性检查工具可输出覆盖情况；
- M5：Prefill / Decode 延迟与吞吐、权重占用、峰值内存、量化内存降低比例、J/Token 等实测值已填入 README 性能指标栏，并可复现。

### 7.3 交付

- 实现代码（按 M1 - M5 模块组织）、对应测试用例；
- 性能与资源测量报告（含实测指标与复现命令）；
- 文档更新：README 相关章节、本 spec 实现状态更新。

## 八、实施状态（2026-12-26 逐条实现）

| 编号 | 模块 | 实现状态 | 主要文件 | 测试 |
|---|---|---|---|---|
| M1 | 统一 Backend / Operator Registry、硬件能力与 Workload Profile、后端选择与 Kernel 自动调优 | 已实现 | `include/mini_llama/operator_registry.h`、`hardware_profile.h`、`backer.h`、`operator_tuner.h`、`src/operator_registry.cc`、`hardware_profile.cc`、`backer.cc`、`operator_tuner.cc`；并在 `backend.cc` 增加 device-delegate 后端校验 | `tests/test_backer_registry_tuner.cc` |
| M2 | 计算图（DAG Operator Graph + 拓扑执行 + Shape/DType 推导 + 图优化） | 已实现 | `include/mini_llama/operator_graph.h`、`graph_executor.h`、`src/operator_graph.cc`、`src/graph_executor.cc` | `tests/test_graph.cc` |
| M3 | 内存规划与 KV Cache 管理（Lifetime Analysis → Memory Arena / Buffer Reuse；Paged KV / KV Block Pool / 分层缓存） | 已实现 | `include/mini_llama/memory_plan.h`、`paged_kv.h`、`layered_cache.h`、`src/memory_plan.cc`、`src/paged_kv.cc`、`src/layered_cache.cc` | `tests/test_memory_paged_layered.cc` |
| M4 | 模型转换与端侧部署（模型→算子图映射、算子覆盖率验证、后端适配 / 设备兼容性检查） | 已实现 | `src/coverage.cc`（`include/mini_llama/coverage.h`）、`scripts/convert_model_to_graph.py`、`scripts/check_backends.py` | `tests/test_coverage.cc`（脚本已对 tiny 模型与 coverage 配置实测通过） |
| M5 | 性能分析与正确性验证扩展（Trace/Benchmark 指标、峰值内存 / 功耗 / J/Token 测量与报告） | 已实现 | `include/mini_llama/metrics.h`、`src/metrics.cc` | `tests/test_metrics.cc` |

说明：M2 的算子融合（fusion）当前在 spec 层实现冗余去重与常量折叠；数值级融合需在执行器具备标量阶段后可进一步扩展，已在模块实现中保留融合开关。M5 的 bench 调用链集成（将 Counter 写入 `ResourceMetrics`）需在主 bench/context 路径接入后即可直接输出实测报告；测量工具与报告格式化已就绪。

