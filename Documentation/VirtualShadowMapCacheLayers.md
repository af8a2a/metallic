# VSM 动态失效统计与静态/动态深度分层（`cacheLayering`）

> **状态：归档（不采纳为默认）— 正确性完成、性能未验证（未通过预声明 Discovery 确认门禁），保留为显式实验。**
>
> - 默认值保持不变：`VirtualShadowMapSettings::cacheLayering = false`（[VirtualShadowMaps.h:139](../Source/Runtime/Render/Shadow/VirtualShadowMaps.h)）、[VirtualShadowMapPass.cpp:37,195](../Source/Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapPass.cpp)、[VirtualShadowMapLightsPass.cpp:202,398](../Source/Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapLightsPass.cpp)。
> - 开启 `cacheLayering=true` 需要同时启用 `cacheEnabled=true`（单灯 `VirtualShadowMapPass` 默认 `cacheEnabled=false`，多灯 `VirtualShadowMapLightsPass` 默认 `cacheEnabled=true`）。现有 one-pass projection 默认开启保持不变。

## 机制与诊断字段

两种 VSM Pass 提供独立的 `cacheDiagnostics` 输出，单面为 32 个 `uint32_t`；多灯按灯表条目分配六个面块，未准入面清零。字段与原因位定义见 [VirtualShadowMapCacheDiagnostics.h](../Source/Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h)。原 `statistics` 的 32 项含义保持不变。

| 字段 | 内容 |
| --- | --- |
| 0 | 失效原因位。场景、几何 publication、投影等可使整面失效；纹理 publication 与细分也可仅影响局部 caster。 |
| 1–4 | 分层是否生效（`layered`）、缓存是否复用（`reused`）、静态/动态 caster 数（`staticCasters` / `dynamicCasters`） |
| 5–10 | 新增、移除、内容变化、变换变化、阴影材质变化、首次动态晋升数 |
| 11–15 | 合成/静态 dirty bounds 与 rectangles、取消录制数 |
| 16–19 | 静态/合成层实际 admitted dirty fine/coarse 页 |
| 20–23 | 两层实际 raster 解码三角实例与输出 primitive 数；仅在字段 28 `rasterWorkAvailable == 1` 时有效 |
| 24–27 | 从静态恢复页（`restoredPages`）、静态复用 fine 页（`staticReusedFinePages`）、静态/合成失效 resident 页 |
| 28 | 分层 raster 工作量计数是否有效（`rasterWorkAvailable`） |
| 29 | 阴影 LOD cut 变化的 caster 数；30–31 保留 |

### 深度分层与工作量边界

- **两层共享虚拟页映射与分配**：两层共用虚拟页到物理页映射、页需求、分配和原 Build 工作表。静态层仅更新静态脏页；合成层脏页先从静态 atlas 恢复深度，再光栅化动态 caster；coarse 页同样分层。最终 projection / PCF / SMRT 读取合成后的深度，过滤与点光跨面采样保持不变。
- **不削减 Build 扫描，且增加固定成本**：分层减少重复的静态几何解码与光栅工作，但不减少完整 Build 扫描；新增静态 atlas 使物理深度 atlas 翻倍，同时引入额外每录制两份筛选缓冲、额外 mesh-task 启动与深度恢复开销。
- **内存统计口径**：多灯 `resourceMemory[0]`（`atlasBytes`）已包含静态+合成两层 atlas 总字节数，`resourceMemory[7]`（`staticAtlasBytes`）为其中的静态子集，**不得重复相加**。

## 多节点 GPU Profiling 采集修复（`profilingOverflow == 0`）

早先多灯图矩阵在 `benchmarkGPUProfile=true` 下触发 timestamp query 溢出，只能临时退化为「仅 profile 分层臂」。本轮已彻底修复：

1. **按执行节点数分配槽位池**：[RenderGraphExecutorRecording.cpp](../Source/Runtime/Render/RenderGraph/RenderGraphExecutorRecording.cpp) 中 `initializeGpuTiming` 将每帧槽位 timestamp 容量修正为 `(executionList.size() + 1) * 2 + 512 * executionList.size()`（保留单节点 256 个 section 的保护上限，使多节点顺序图不再挤占单一 256-section 共享池）。
2. **新增独立 RHI 回归**：[GPUProfilingTests.cpp](../tests/rhi/GPUProfilingTests.cpp) 新增 `RHICommand.gpu_profiling_multi_node_sequential_budget`（3 个顺序节点 × 150 个 GPU scope = 450 > 原 256 共享池，断言 `profilingOverflow == false`），同时保留原有 `RHICommand.gpu_profiling_scope_budget` 单节点溢出护栏测试。
3. **移除临时降级**：[VirtualShadowMapQualityTests.cpp](../tests/rhi/VirtualShadowMapQualityTests.cpp) 中 `RHIRendering.virtual_shadow_map_cache_layer_projection_equivalence` 已移除 `arm == 0` 限制，全部 3 个臂（`Standard`、`NoDebug`、`StatisticsFallback`）在 86 个状态下均启用 `benchmarkGPUProfile=true`，实测全部 **`profilingOverflow == false`**（单帧有效 section 数：`NoDebug` 8–181、`Standard` 9–182、`StatisticsFallback` 8–233）。

## 受控动态场景 Cold/Warm A/B 与显存配对证据（2026-12-14）

### 实验设计与预声明预算

使用 [VirtualShadowMapCacheLayering.py](../Tools/Perf/VirtualShadowMapCacheLayering.py)（单元测试见 [TestVirtualShadowMapCacheLayering.py](../tests/perf/TestVirtualShadowMapCacheLayering.py)）在受控 P4/OpenPBR 持续动态 caster 场景上执行独立进程测量：

- **环境**：Windows x64 `RelWithDebInfo`（`E:\metallic\build-ci`），NVIDIA GeForce RTX 5060（驱动 `621.01`），Vulkan SDK / VVL `1.4.363.0`。
- **受控场景**：`Asset/LookDev/OpenPbrDefault/OpenPbrDefault.gltf`，分辨率 `1920x1080`，`physicalPageBudget = 2048`，多灯 VSM（`cachedFaces = 9`）。`Preview_Mesh`（70,808 三角，占 **80.223%**）保持静态；`Calibration_Mesh`（17,456 三角，占 **19.777%**）在帧 `1..95` 沿周期 `period = 32` 持续平移，覆盖完整 32 帧预热与 64 帧稳态窗口。
- **预声明 `Budget.json`**（写入时间 `2026-12-14T11:55:25.706807+00:00`，严格早于首个 GPU 进程；`SHA-256 = 790c9d4c769a267370bba5e800b2bcc3ea39298082cb1257441cc780393a1117`）：
  - **Discovery**：3 个独立 ABBA 区组（12 个独立进程，每进程 96 帧 = 32 帧预热 + 64 帧计测；帧 0 单独计作 Cold 全建，帧 `32..95` 计作 Warm 持续移动）。
  - **进入 Confirmation 的硬性预声明门禁**：Warm `shadowsMs` 估计收益 `>= +5.0%`、Warm `graphMs` 95% CI 下界 `>= -2.0%`、Cold `shadowsMs` 估计值 `>= -25.0%`（单侧回退不超过 25%）。任一不满足则严格停机归档，**不进入 Confirmation、不剔除异常进程、不追加样本**。
  - **Arm A**：`cacheEnabled=true, cacheLayering=false`；**Arm B**：`cacheEnabled=true, cacheLayering=true`（其余所有图属性、光源、分辨率、相机与动态轨道逐字节一致）。

### 诊断运行（VVL + Sync Validation ON，2 进程 × 64 帧）

- **状态**：`diagnostic_passed`；两臂 `validationMessages`（`metallic-validation-v1`）均为 `captureFailed=false, count=0, messages=[]`；帧 `[0, 1, 32, 63]` 的 `png` / `HDR` / `depth` / `shadow` 全部**逐字节一致**（`exact = true`）。
- **`cacheDiagnostics` 暖态中位数（Arm A -> Arm B）**：
  - `staticCasters`：`18 -> 9`，`dynamicCasters`：`0 -> 9`
  - `staticDirtyFinePages`：`0 -> 0`，`staticDirtyCoarsePages`：`0 -> 0`
  - `compositeDirtyFinePages`：`406.5 -> 406.5`（区间 `403..419`），`compositeDirtyCoarsePages`：`6 -> 6`
  - `restoredPages`：`0 -> 412.5`（`409..425`），`staticReusedFinePages`：`0 -> 420.0`（`406..429`）
  - `staticDecodedTriangles`：`0`，`dynamicDecodedTriangles`：`374,109.0`（`368,511..375,346`）
- **GPU 工作量计数器（`gpuWork` 暖态中位数 / 冷态首帧）**：

| 工作量指标 | Arm A（单层缓存） | Arm B（静态/动态分层） | 暖态变化 | 冷态首帧（A -> B） |
| --- | ---: | ---: | ---: | ---: |
| `buildDecodedTriangles` | 381,416 | 381,352 | -0.02% | 381,672 -> 381,672 |
| `rasterCoarseGroups` | 529,584 | 1,059,168 | +100.00% (2.00x) | 794,376 -> 1,588,752 |
| `rasterFineGroups` | 1,383,370 | 2,482,679 | +79.47% (1.79x) | 1,456,538 -> 2,913,076 |
| `rasterDecodedTriangles` | 1,912,954 | 374,109 | **-80.44%** | 2,250,914 -> 2,250,914 |
| `rasterOutputPrimitives` | 1,831,892.5 | 365,084 | **-80.07%** | 1,916,405 -> 1,916,405 |
| `rasterClearedPages` | 412.5 | 412.5 | 0.00% | 437 -> 874 (2.00x) |

### 显存配对数据（`memory[0]`/`memory[7]` 与 `Device::memoryBudget()`）

| 显存指标 | Arm A（单层缓存） | Arm B（静态/动态分层） | 增量（B - A） |
| --- | ---: | ---: | ---: |
| VSM `memory[0]` `atlasBytes`（冷=暖=峰） | 134,217,728 B（128.000 MiB，2048 页） | 268,435,456 B（256.000 MiB，4096 页） | **+128.000 MiB（2.0x）** |
| VSM `memory[7]` `staticAtlasBytes`（`memory[0]` 子集） | 0 B（0.000 MiB） | 134,217,728 B（128.000 MiB） | +128.000 MiB |
| VSM `bufferBytes`（冷 / 暖+峰） | 76,171,876 / 76,635,376 B | 121,102,420 / 121,739,308 B | **+45.10 MiB** |
| VSM `publicOutputBytes` | 497,664,000 B | 497,664,000 B | 0 B |
| `Device::memoryBudget()` `liveAllocationBytes`（暖态） | 1,740,755,088 B | 1,920,076,848 B | **+171.015 MiB** |
| `Device::memoryBudget()` `liveAllocationBytes`（冷/峰值） | 1,774,562,688 B | 1,953,711,040 B | **+170.849 MiB** |
| ↳ `FrameResources` 域增量 | — | — | **+128.000 MiB** |
| ↳ `Other` 域增量（暖 / 峰） | — | — | **+42.741 / +42.745 MiB** |
| `deviceLocalAllocationBytes`（暖 / 峰） | — | — | **+171.015 / +170.849 MiB** |
| `deviceLocalBlockBytes`（暖 / 峰） | — | — | **+170.741 MiB** |
| `deviceLocalUsageBytes`（暖 / 峰） | 1,917,497,344 B | 2,098,671,616 B | **+172.781 MiB** |

> **峰值与在途旧代 Atlas 生命周期说明**：
> - 在本实验固定的 `physicalPageBudget = 2048` 稳态运行中，两臂均未触发 atlas 重建，`FrameResources` 与 `memory[0]` 满足 **冷态 = 暖态 = 峰值**，峰值**不包含**在途旧代 atlas。
> - 当运行时发生 `cacheLayering` 开关切换（`false <-> true`）或 `physicalPageBudget` 调整时，被替换的旧代 atlas 会由已提交的命令缓冲区继续持有，直到对应 GPU submission fence 完成后才释放；因此在此类瞬态切换窗口内，`Device::memoryBudget()` 的 `peakAllocationBytes` 与底层分配器使用量会**同时计入新代与在途旧代 atlas**（例如 `128 -> 256 MiB` 切换瞬态峰值达 `384 MiB`，`256 -> 256 MiB` 重建瞬态峰值达 `512 MiB`）。

### Discovery 耗时结果（3 ABBA 区组 = 12 独立进程，VVL OFF）

正百分比表示 Arm B（`cacheLayering=true`）更快，负百分比表示更慢；估计值与 95% 区间基于 3 个完整 ABBA 区组对数比（Student-t 自由度 2），未剔除任何进程。

| 状态 / GPU 区间 | Arm A 中位数（ms） | Arm B 中位数（ms） | ABBA 收益估计 | 95% 置信区间 | 区组收益 `[B0, B1, B2]` | 备注 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **Warm** `shadowsMs`（帧 `32..95`） | 47.204 | 36.421 | **+28.80%** | `[-2.58%, +50.58%]` | `[+22.68%, +22.31%, +39.91%]` | `spreadWarning=true` |
| **Warm** `graphMs`（帧 `32..95`） | 49.396 | 38.338 | **+29.43%** | **`[-7.32%, +53.60%]`** | `[+23.01%, +21.43%, +41.91%]` | `spreadWarning=true`；下界越过 `-2.0%` 护栏 |
| **Warm** `vbufferMs`（帧 `32..95`） | 0.5765 | 0.5764 | +15.60% | `[-75.38%, +59.38%]` | — | 受末进程 `process-12-A` 尖峰影响 |
| **Warm** `deferredMs`（帧 `32..95`） | 0.6623 | 0.6607 | +0.18% | `[-0.11%, +0.48%]` | — | `spreadWarning=false` |
| **Cold** `shadowsMs`（帧 0 全建） | 48.314 | 50.686 | **-9.06%** | `[-25.72%, +5.40%]` | `[-2.09%, -12.40%, -13.04%]` | 静态+合成双层全建与双倍清页成本 |
| **Cold** `graphMs`（帧 0 全建） | 59.520 | 65.532 | **-8.41%** | `[-15.44%, -1.81%]` | `[-5.84%, -8.16%, -11.31%]` | 首帧整图确定性变慢 |

**进程级透明度说明**：前 11 个进程高度稳定（Arm A 进程 1–5：`shadowsMs = 46.85, 46.02, 47.15, 47.26, 47.64 ms`，`vbufferMs = 0.572..0.580 ms`；Arm B 全部 6 个进程：`shadowsMs = 36.19, 35.62, 36.51, 36.83, 36.33, 36.62 ms`，相对跨度仅 `3.33%`）。仅在最后一个进程 `process-12-A`（区组 2）出现了瞬时宿主机 GPU 竞争尖峰（`vbufferMs` `0.575 -> 1.593 ms`，`shadowsMs` `47.2 -> 77.35 ms`，`graphMs` `49.2 -> 88.49 ms`），将区组 2 增益抬高至 `+39.91% / +41.91%` 并显著拉宽了 3 区组 Student-t 95% 区间，导致 Warm `graphMs` 下界跌至 `-7.32%`（低于 `-2.0%` 门禁）。遵循预声明停机规则（不事后剔除样本、不补跑），Discovery 判定为 **`stop_archive_not_promising`**。

## 归档决策与重新开启条件

1. **当前结论**：**归档，不采纳为默认值**，`cacheLayering` 保持默认 `false` 并保留为显式实验开关。
   - 虽然在 80.2% 静态 + 19.8% 持续动态几何的受控场景下，分层将暖态光栅解码三角数削减了 **80.44%**（`1,912,954 -> 374,109`）、并将 Arm B 的稳态 `shadowsMs` 稳定在 `~36.4 ms`（对比无尖峰 Arm A `~47.2 ms`），但本次严格遵守预声明预算的 Discovery 未能通过 `graphMs lower95 >= -2.0%` 确认门禁，且分层引入了确定性的 **`+171.0 MiB` 稳态显存开销**（`+128.0 MiB` 静态 atlas + `+45.1 MiB` VSM 辅助缓冲 / `+42.7 MiB` `Other` 域）以及 **`-9.06%` 的首帧 Cold `shadowsMs` 回退**（`graphMs -8.41%`）。
   - 该成本在全静态或轻动态场景下无法回收，因此不适合作为全局默认开启项；`VirtualShadowMapProductionOptimizations.md` 默认固化表不作改动。
2. **后续若重新评估为默认或场景级策略，必须同时满足**：
   - 在独占/零宿主机竞争环境下重新执行全新的预声明预算（3 区组 Discovery 通过全部门禁 -> 5 区组独立 Confirmation 确认）；
   - 同步补齐「静态/纯相机移动场景」回归测试（验证双倍 atlas 与 `+45 MiB` 辅助缓冲在无动态 caster 时的净成本）；
   - 在显存预算策略中明确 `+171 MiB` 稳态与 `384–512 MiB` 切换瞬态峰值的摊销/预算上限（例如按场景动态比例或预算阈值自动升降级）。

## 验证记录与复现命令（2026-12-14）

全部验证在 `E:\metallic\build-ci`（RTX 5060，驱动 `621.01`，Vulkan SDK/VVL `1.4.363.0`）上通过，0 跳过、0 VUID：

- **Python 单元测试**：`tests/perf/TestVirtualShadowMapCacheLayering.py`（`-B` 与 `-B -O` 均 **6/6 PASS**）。
- **多节点 GPU Profiling 回归**（`mapped` 与 `native`，`--rhi-bindless --rhi-validation`，0 VUID）：
  - `RHICommand.gpu_profiling_scope_budget`：**PASS**
  - `RHICommand.gpu_profiling_multi_node_sequential_budget`：**PASS**（450 scopes 跨越 3 顺序节点，`profilingOverflow == false`）
- **VSM 分层正确性矩阵**（`mapped`，`--rhi-bindless --rhi-validation`，0 VUID）：
  - `RHIRendering.virtual_shadow_map_cache_layers`（102 状态，覆盖原 76 状态超集）：**PASS**
  - `RHIRendering.virtual_shadow_map_cache_layer_projection_equivalence`（86 状态 × 全部 3 臂启用 `benchmarkGPUProfile=true`，`profilingOverflow == false`）：**PASS**
- **静态审计**：`Tools/CheckShaderModules.py`、`Tools/CheckRepositoryConventions.py`、`Tools/CheckSceneStreamingBoundary.py` 全部通过。

复现命令（使用仓库外的全新输出目录）：

```powershell
# 1. 多节点 GPU timing 回归与 VSM 正确性矩阵（VVL + 同步校验）
E:\metallic\build-ci\tests\MetallicRHITestsRenderGraph.exe --rhi-bindless --rhi-validation --gtest_filter="RHICommand.gpu_profiling_scope_budget:RHICommand.gpu_profiling_multi_node_sequential_budget"
E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe --rhi-bindless --rhi-validation --gtest_filter="RHIRendering.virtual_shadow_map_cache_layers:RHIRendering.virtual_shadow_map_cache_layer_projection_equivalence"

# 2. 受控动态场景 Cold/Warm A/B 与显存配对（预声明 Budget.json + 严格停机规则）
E:\metallic\.venv\Scripts\python.exe -B -m unittest tests/perf/TestVirtualShadowMapCacheLayering.py -v
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/VirtualShadowMapCacheLayering.py prepare-cases E:\metallic\.tmp\vsm-cache-layering\Cases
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/VirtualShadowMapCacheLayering.py run --phase diagnostic --cases-dir E:\metallic\.tmp\vsm-cache-layering\Cases\Diagnostic --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe --budget E:\metallic\.tmp\vsm-cache-layering\Cases\Budget.json --output E:\metallic\.tmp\vsm-cache-layering\Diagnostic
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/VirtualShadowMapCacheLayering.py run --phase discovery --cases-dir E:\metallic\.tmp\vsm-cache-layering\Cases\Timing --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe --budget E:\metallic\.tmp\vsm-cache-layering\Cases\Budget.json --diagnostic E:\metallic\.tmp\vsm-cache-layering\Diagnostic --output E:\metallic\.tmp\vsm-cache-layering\Discovery
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/VirtualShadowMapCacheLayering.py report E:\metallic\.tmp\vsm-cache-layering\Discovery E:\metallic\.tmp\vsm-cache-layering\Report --budget E:\metallic\.tmp\vsm-cache-layering\Cases\Budget.json --diagnostic E:\metallic\.tmp\vsm-cache-layering\Diagnostic
```

相关文档：[VirtualShadowMapProductionOptimizations.md](VirtualShadowMapProductionOptimizations.md)、[VirtualShadowMapProfiling.md](VirtualShadowMapProfiling.md)、[VirtualShadowMapsGPUProfile.md](VirtualShadowMapsGPUProfile.md)。
