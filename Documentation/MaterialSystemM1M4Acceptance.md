# 材质回归的执行上下文与像素判据

本页记录 [#49](https://github.com/af8a2a/metallic/issues/49) 的回归边界。原始数据保留在每次运行独立的输出目录，截图和 GPU 计时都不能替代线性 HDR 比较。

## 怎样复核一次逐位一致的结论

在同一台机器上固定构建、驱动、工作色域、描述符模式和 [Cases.json](../LookDev/MaterialSystem/Cases.json)。使用独立输出目录连续启动两次 `RHIRendering.material_asset_phase0_equivalence`。第三次启动在同一进程中先运行 `RHIRendering.material_phase0_baseline`，再运行资产往返用例。不要把独立重跑的结果覆盖到组内结果上。

[MaterialBaselineTests.cpp](../tests/rhi/MaterialBaselineTests.cpp) 在报告中保存 PID、测试名、筛选条件、选中用例数、基线序号和资产往返标志。多用例进程按序号和用例名分目录保存。每个场景记录所有执行 ID、捕获帧、环境首次就绪帧和状态转换。需要环境光的场景在任何采样帧拿不到 Ready 和有效贴图都会失败。基线和 Fiber 资产等价测试为首次解码留出 30 秒，运行时仍使用原有策略。

[MaterialBaseline.py](../Tools/Perf/MaterialBaseline.py) 校验封存文件、时序和图像大小，A/A 比较使用原始 RGBA 格式与文件 SHA-256，RGB 误差按双精度计算。正负零或存储格式不同不会被数字相等掩盖。仅启动一次时，可重复性标记为未测试。旧报告缺少上下文时保留空值，不能据此推断环境首次就绪帧。计时工具要求独立进程，混合用例的 HDR 另行逐字节比较。

## 环境解码时序与经度舍入

- 历史文件在提交 `1780098f` 记录了一次同进程复现。第二次 PT 的第 0 帧还在 Loading 且没有贴图，第 1 帧才 Ready。累积历史随之改变，RGB RMSE 为 0.00045564657，最大差为 0.05359751。该提交已加入初次解码等待和状态检查。
- 本次在每个场景都从第 0 帧 Ready、执行 ID 连续时仍复现了两种 PT 结果。修复前，同一二进制的双用例组首个直接渲染与独立资产往返相比，33,777 个像素不同，RGB RMSE 为 9.78049e-9，最大差为 2.38419e-7。相同用例在两个独立进程中也可能产生差异。单次复测相同不足以判断稳定性。

将 PT 的 `diagnosticSampleFrame` 固定为 10，关闭累积，保持 768 × 768、每帧 4 个样本、最大深度 12。流送稳定后仍观察到两种图像，冻结加速结构和驻留集后也能复现。临时诊断将第一跳的环境采样方向与命中、遮挡和辐射度分开记录。经度 `2πu − π` 显式融合乘加与强制先对乘积舍入分别逐位重现两组诊断值，覆盖全部 17,396 个变化分量。两种舍入会改变光照方向和后续 BSDF 权重。不能据此定位驱动内部优化，也无法从早期 Phase 8/9 汇总值还原其每一帧。

[EnvironmentSampling.slang](../Shaders/Modules/SceneSurface/EnvironmentSampling.slang) 通过共享的经度函数显式使用 `fma`。去掉诊断探针后，固定采样连续运行 4,096 帧，从执行 ID 3 起，mapped、native 各 120 次回读全部匹配融合结果。生产着色器的 SPIR-V 有一条以 2π 和 −π 为常量的 `Fma`，通过 Vulkan 1.3 的 `spirv-val`。自动回归在 mapped 和 native 下各验证 24 组纹理、每组 65,536 个确定性样本，逐位对照 CPU 的 `std::fma`。

## 编辑、热重载和透明覆盖

- `stream_metadata_contract` 连续三次独立运行通过，另验证了 native 及 Rec.709。原先基色显示有一个 UNORM 码值的舍入差，且只编辑 RGB 也会重建实例。基色调试输出显式选取最近的 8 位码值。GPUScene 在拓扑验证完成后提交纯 RGB 编辑，分别追踪实例和材质表修订。128 × 128 全图按硬件覆盖逐像素核对，背景不变，恢复后与原图一致，恰好两次材质表增量上传。联合变换编辑和提交失败重试另有 GPU 回读。
- `MetallicRHICPUTests --gtest_repeat=3` 连续三轮各 71 项通过，包含 `slang_shader_background_hot_reload`。删除系统错误、删除前文件已不存在、收到错误路径、等待超时和重建失败分别报告。原始日志不足以反推历史失败属于哪一种。
- NTC alpha 不受支持。提交 `e49a46c3` 已移除热路径的 NTC 解码。导入器拒绝直接选中的 NTC 基色图像以及没有常规源的可选神经纹理扩展，并报告材质与纹理索引。即使当前材质不透明也要保证后续切换透明模式安全。存在有效常规源时继续使用常规图像。测试覆盖 MASK、BLEND、普通和流送元数据导入、外部 glTF/GLB 的 MIME 提示、直接 URI 及无效索引。

## 固定累积起点

CPU 的执行 ID 连续，GPU 的有效累积仍可能中途归零。[流送光线查询](../Shaders/Modules/ScenePathTracing/StreamSceneRayQuery.slang) 在可见几何或影响光照的场外几何改变时重置历史。异步页加载完成时间会影响重置帧。

以同一个二进制连续启动两个 native 资产往返进程为例。两次环境贴图均从第 0 帧 Ready，执行 ID 都是 0–255。Claire 的驻留页数分别在第 3、5 帧达到当前视图的稳定值 28，总共 133 页。117,721 个像素不同，RGB RMSE 为 0.0009691564，最大差为 0.14861906。保持最后一帧相同，主动在这两帧开启累积，各自逐字节重现了原来的两张图。

| 开始累积的执行 ID | 最后执行 ID | GPU 读回的累积帧数 | 每像素样本数 | RTXCRChiang 的 SHA-256 前缀 |
| --- | --- | --- | --- | --- |
| 3 | 255 | 253 | 1,012 | `9c6b2c9822fc` |
| 5 | 255 | 251 | 1,004 | `734715490320` |
| 8 | 263 | 256 | 1,024 | `d290b6815143` |

默认两个 PT 场景显式设置 `streamingPrimeFrames = 8`。前 8 次执行不累积，保留同一渲染图和流送状态，记录驻留页与环境资源修订。随后开启累积，保留原来的 256 个采样帧和帧 32–95 的计时窗口。未改动随机种子，也没有冻结几何。Deferred 不累积，仍运行 256 帧。未指定预热的其他配置不增加执行次数。

[MaterialAccumulation.h](../tests/rhi/MaterialAccumulation.h) 在最后一次执行后读取历史纹理中全屏共享的有效帧计数。如果流送继续影响累积，导致有效帧数小于声明值，测试会失败。8 次执行只是这两个场景的设置。独立 Fiber 资产等价测试也核对 64 帧历史，使用编辑前、资产绑定后、编辑后和重新加载的图像复核。

## 运行时材质回读

[MaterialRuntimeTests.cpp](../tests/rhi/MaterialRuntimeTests.cpp) 另有两组回读。在 `mapped` 和 `native` 下各自单独运行两个用例，再用以下筛选条件在同一进程内连跑。每次使用空的独立输出目录，保留 `--rhi-bindless --rhi-validation`。

```text
--gtest_filter=*material_feature_policy_rendering:*material_runtime_hdr_capture
```

| 文件 | 输入和执行 ID | 检查 |
| --- | --- | --- |
| `FeatureComparison.json` | LookDev 的 Auto 和 Dynamic，256 × 256，各 0–7 | 最后一帧比较原始 RGBA32F，相对 RMSE ≤ 1e-5。首帧后管线构建数不再增加 |
| `MaterialRuntimeHDR.json` 的 Reference | LookDev，768 × 768，8–263，每帧 1 样本 | GPU 历史 256 帧。Phase 0 的 OpenPBR 每帧 4 样本，不能作为这张图的逐位参考 |
| 同上的 Deferred | LookDev，768 × 768，0–255 | 固定 LOD 的 VBuffer 在回读时全驻留，策略比较也要求相同条件 |
| 同上的 PathTrace | Claire，768 × 432，8–263，每帧 4 样本 | GPU 历史 256 帧 |

两个报告都保留进程、筛选条件、执行 ID、环境资源修订和回读时的流送统计。环境必须从执行 0 就绪，采样期间始终匹配请求的设置。两个 PT 输出按上节的方法准备流送并核对实际历史。逐位复核时按相同输出名比较不同进程的浮点文件，避免将 PID 和流送时序也当成像素数据。

在 `daf97e09`、RTX 5070 Ti、驱动 621.01、Slang 2026.18.2 和 ACEScg 上做过以下临时对照，两种描述符模式结果一致。

- 两边均使用 1 × 1 占位图也会得到零误差。只让 Auto 加载请求的贴图，Dynamic 保持加载中或显式清空路径，都得到相对 RMSE 0.47997682，65,536 个像素全部不同。两边都从执行 0 使用请求的贴图时逐字节相同。只改 Dynamic 底色的反例仍以 0.233218 失败。
- 异步加载时，Reference 分别到执行 187 和 177 才拿到贴图，GPU 最终只有 69 和 79 帧。只等待环境解码后两个 PT 输出均为 253 帧。再加 8 次流送准备后均为 256 帧。故意在采样帧 192 关闭累积、193 重新开启，测试读到 63 帧并拒绝该回读。
- 旧基线也有预期的版本差异。保持可执行文件和输入不变，仅切换 `d1689204` 涉及的七个着色器，再恢复原文件。两种模式的 Phase 0 OpenPBR PT 和 Claire 分别复现切换前后的各自散列，Deferred 始终一致。该提交改变了次级射线的最小距离，跨版本比较需先核对着色器。

## 2026-12-12 的实测范围

Windows x64 Debug，GeForce RTX 5070 Ti，驱动 621.01，Slang 2026.18.2，Vulkan SDK 1.4.363，ACEScg。八个进程使用同一份 `MetallicRHITests.exe`，SHA-256 为 `ff3c1b6036668814f545dc46f32c67ffbaf575abb6aebb5eb29b46d399e3b2f5`。每次使用 `--rhi-bindless --rhi-validation --output-dir <独立目录> --gtest_filter=<筛选条件>`。分别将 `METALLIC_SLANG_DESCRIPTOR_MODE` 设为 `mapped` 和 `native`，依次执行下表四次。

| 每种模式的启动顺序 | 进程内用例数 | 该进程保留的 HDR |
| --- | ---: | --- |
| A、B，各自独立 | 各 1 | 各 3 张，资产往返 |
| C，双用例 | 2 | 6 张，直接渲染和资产往返 |
| D，混合组 | 8 | 6 张，直接渲染和资产往返 |

A、B、C 的用例名见上文。D 的筛选条件如下。

```text
*gpu_scene_cpu_core:*stream_metadata_contract:*material_value_ir:*material_asset_upload_equivalence:*material_phase0_baseline:*material_asset_phase0_equivalence:*environment_ldr_source_color_space:*frame_environment_submission_recovery
```

总计 36 张 RGBA32F。每种模式下用 A 对比剩余 5 份结果的 3 个场景，再跨模式比较两份 A。33 次原始文件比较全部相同，RGB RMSE 和最大绝对差均为 0，alpha 变化像素为 0。所有采样序列的第 0 帧环境都已就绪，两个 PT 场景在预热期间也保持就绪。OpenPBR PT 采样期间驻留 19/69 页，Claire 驻留 28/133 页。这里比较的是当前视图所用的页。

| 场景 | 采样执行 ID | GPU 读回累积帧数 | RGBA32F 的 SHA-256 前缀 |
| --- | --- | ---: | --- |
| OpenPBRPathTrace | 8–263 | 256 | `2f65ce9e1a0e` |
| OpenPBRDeferred | 0–255 | 无累积 | `aa00f269a2c3` |
| RTXCRChiang | 8–263 | 256 | `d290b6815143` |

逐位一致仅适用于上表的输入、采样范围、进程上下文和软硬件组合。改变预热次数会改变 PT 的采样序列。与早期冻结图像比较时必须同时提供当时的原始文件、采样帧范围和环境记录。本次没有重建早期 Phase 0 的归档，也没有验证整个 RHI 套件或跨驱动可重复性。

## 扩大联跑后定位的球谐投影差异

在本地集成树运行材质筛选组，65 项按普通套件运行，另 2 项手动基准单独启动。一次 mapped 复跑的直接 OpenPBRDeferred 得到 `33e9845a7917`，同进程资产往返仍是 `aa00f269a2c3`。执行 ID 均为 0–255，环境从第 0 帧就绪，69 页全部驻留。在 589,824 个像素中有 46,529 个像素的 53,193 个 RGB 分量变化，最大绝对差 3.5762787 × 10⁻⁷（最大 5 ULP），RGB RMSE 为 1.377636 × 10⁻⁸。alpha 未变，未发现非有限值。

单独重建渲染图 12 次，每次抽样 5 帧，再从一段 2,048 帧的稳态序列中抽取 62 帧，122 次都没有复现。在本分支中加入前序用例后，native 下再次得到与 mapped 完全相同的异常文件。可用以下筛选条件复核这组用例，必须保留同一进程的直接和往返结果。

```text
*material_graph_scene:*material_phase0_baseline:*material_asset_phase0_equivalence
```

用临时诊断分别读取送入 GPU 的贴图及 mip、球谐投影的 65,536 组部分和、9 个余弦卷积后的系数和镜面预过滤缓冲区。两种输出使用相同的 178,956,976 字节贴图和同一份镜面光照。首个差异已经出现在部分和中，57,018 组受影响。把它们按 GPU 顺序在 CPU 上归约，分别逐位得到两组最终系数，其中 15 个 RGB 分量不同。

对 White Studio 的 4,096 个列中心，用 CPU 分别计算 `std::fma(u, 2π, −π)` 和先将乘积舍入为 FP32 再减 π 的经度。两种计算在 2,071 列上不同。将角度直接放入仅用于诊断的贴图 alpha 通道，让投影读取预计算的角度，保持原始 RGB 和后续积分不变。下表两行在 mapped、native 下均逐字节复现。散列均为 SHA-256 前缀。

| 经度计算 | 部分和 | 球谐系数 | OpenPBRDeferred |
| --- | --- | --- | --- |
| 融合乘加 | `59a6b58d8b72` | `fc9b671eed12` | `aa00f269a2c3` |
| 分步舍入 | `b74e442565f9` | `500954f847e6` | `33e9845a7917` |

[球谐投影](../Shaders/Features/Environment/EnvironmentLightingPrecompute.slang) 和路径追踪共用 [environmentLongitudeFromU](../Shaders/Modules/Lighting/EnvironmentPrefilter.slang) 的显式融合乘加。固定 256 × 128 的镜面预过滤保留原采样格。试验中把它一并修改会让 10,800 个像素变化，即使球谐系数已正确。两组生产 SPIR-V 通过校验，SH 路径经度均为 `Fma`。去掉诊断后，上述前序组合在两种模式下共 12 份 HDR 与原始验收结果相同。自动回归增加了 4,096 列、16 个纬度的经度逐位检查及方向检查。控制实验确定了两种舍入的数值影响，未判定驱动内部选择不同指令的时机。
