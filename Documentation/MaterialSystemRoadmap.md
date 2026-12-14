# Metallic 材质系统推进路线图（M1–M8 现状与决策索引）

本文汇总 Metallic 材质系统 M1–M8 的当前落地状态、已生效的架构决策与对应验收文档索引。每个里程碑的实测证据与约束以各自专项文档为准，不把规划文字视为已交付状态。

## M1–M8 总览

| 里程碑 | 范围 | 当前状态 | 权威文档 |
| --- | --- | --- | --- |
| **M1–M3** | 统一材质定义/实例资产（`.materialdef` / `.material`）、三阶段 `Material / Closure / PreparedClosure` 接口、自定义 Value IR 与稀疏 Program 分箱 | **已交付**（声明范围内通过基线与三进程 A/A 验收） | [MaterialSystemM1M4Acceptance.md](MaterialSystemM1M4Acceptance.md) |
| **M4** | 可组合 Surface Closure IR（`SingleSlab` / `DualSlab`、`Mix` / `Layer`、`DielectricCoat`）接入场景 Deferred 与 Path Tracing | **已交付** | [MaterialSystemM4SceneClosure.md](MaterialSystemM4SceneClosure.md) |
| **M5（调度与存储）** | Program→Family 逻辑分类、全屏 Packed Closure Buffer 评估、生产调度观测与 Wavefront vs Fused 实测裁决 | **Phase 12 收口（否决 Packed Closure Buffer 默认转正；生产保留 `mode=fused` + 持续只读观测；`wavefrontPathTrace` 保留显式实验）** | [MaterialSystemPhase12.md](MaterialSystemPhase12.md) |
| **M5（创作前端与扩展）** | `MaterialGraph` 多材质原子批量应用/撤销、`MetallicMaterialCompile --scene` 批量导出、受审 `CustomSurfaceClosure` 注册表与越界精准诊断 | **已交付**（任意原生 Slang 模块加载明确不做） | [MaterialSystemM5MaterialGraph.md](MaterialSystemM5MaterialGraph.md) |
| **M6–M7** | 独立 Fiber（RTXCR Chiang）三阶段接口、原生变半径 Strand Visibility、RT 曲线/次级反射与远场近似 | **已交付**（含 RT 反射与可见性/RT 一致性验收） | [FiberStrandsRTAndFarField.md](FiberStrandsRTAndFarField.md) |
| **M8** | 统一按命中点独立求值的 Surface/Fiber ray execution 契约、`RayMaterialQueue` 生产 Path Tracing 消费者（`rayMaterialQueue`，默认关闭）与溢出/代际重试诊断 | **已交付** | [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md) |

## M5 存储与调度决策表

| 路线 / 候选项 | 当前默认 | 实测结论与决策 | 依据与详细数据 |
| --- | --- | --- | --- |
| **VisibilityBuffer Deferred `mode=fused` + Program→Family 逻辑分组** | **生产默认开启** | **保留为生产默认**：4 个真实 LookDev 生产场景（`1/1` 至 `12/2`）唯一 Material SPIR-V 为 `1.78–7.21 MiB`（`1,862,720–7,561,608 B`，`< 16 MiB`），CPU 记录 `0.056–0.109 ms`，两进程元数据与 HDR 100% 逐字节可复现；冷空缓存 PSO 耗时（`8.48–16.15 s`）由 Vulkan 管线缓存与 Slang 模块 IR 缓存（[PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)）缓解 | [MaterialSystemPhase12.md](MaterialSystemPhase12.md#3-ac1--production-scene-materialclosureclassification-logs) |
| **全屏 Packed Closure Buffer（M5 Split-Buffer）** | **未接入生产默认（否决）** | **否决默认转正**：Phase 11 实测 96 B/像素载荷在 `1024x512` 需额外 `48.0 MiB` 载荷 / `50.125 MiB` 总显存（1080p 约 `199 MiB`、4K 约 `795 MiB`），当前生产场景尚未同时突破程序数（`>= 16`）与 SPIR-V（`>= 16 MiB`）重评门槛 | [MaterialSystemPhase12.md](MaterialSystemPhase12.md#1-executive-decision--phase-11-payload-budget-context) |
| **Path Tracing `wavefrontPathTrace`** | **显式实验（默认 `false`）** | **暂不转正**：RTX 5060 3 轮 AB/BA/AB 实测在重次级弹射负载（`Opaque1` `-26.86%`、`Mixed1` `-57.20%`、`SubstanceShowcasePT` `-15.53%`）收益远超噪声，但 `ABeautifulGame` 存在 `6.63e-5` HDR 偏差（未过 `2e-5 + 2e-5·\|ref\|` 门槛）、GPU 退化 `+17.05%` 且每帧 CPU 提交增至 `12x–24x`（`+0.23–0.48 ms`） | [MaterialSystemPhase12.md](MaterialSystemPhase12.md#5-ac3--equal-workload-wavefrontpathtrace-vs-fused-path-tracing-ab) |
| **Path Tracing M8 `rayMaterialQueue`** | **显式可选（默认 `false`）** | **保留为受验证可选路径**：次级命中分类队列已接入 `ScenePathTracePass` 生产路径，与 fused OpenPBR/Slab 达到逐位 HDR 一致，并在容量溢出时 fail-closed 诊断 | [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md) |
| **Path Tracing 实验后端治理与等价策略** | 全部默认关闭 | RT pipeline 正式关闭默认晋升；所有后端对比遵循统一 Tier A/B/C 与 1-ULP 判定流程 | [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md)、[PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md) |

## 相关工具与测试入口

- 调度观测与 Wavefront A/B：`Tools/Perf/MaterialSchedulingObservation.py`、`tests/perf/TestMaterialSchedulingObservation.py`
- M5 创作前端与批量导出：`Source/Tools/MaterialCompileMain.cpp`、`tests/scene/MaterialGraphTests.cpp`、`tests/rhi/MaterialGraphTests.cpp`
- M8 队列与一致性回归：`tests/rhi/RayMaterialTests.cpp`、`Tools/ShaderWarmup.cpp`（[ShaderWarmup.md](ShaderWarmup.md)）
