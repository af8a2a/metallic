# GPU-Driven 地形 Cluster 化可行性分析与重基线结论（Issue #32）

> **更新结论与日期（2026-12-14，基线 `origin/modernization` `32122874`）**
>
> - **M0（统一流式 Visibility Buffer + HZB + 混合光栅 + 延迟 OpenPBR + VSM/RT）**：**已在主线完成**，原 2026-08-14 版文档关于"`GPUDrivenStreamAsset` 仅输出调试色、无 VBuffer/HZB/材质"的前提已被彻底取代。
> - **M1（高度场离线烘焙为 `.meshstream.bin` + 边界锁/裙边 + 与普通网格同图渲染）**：**已在主线完成并具备自动化回归**（`Tools/BuildTerrainMesh.py`、`Tools/BuildTerrainVSMSample.py`、`Tools/BuildTerrainRegions.py`、`Tools/BuildAncientRiftValleySample.py`、16-region `AncientRiftValley4x4` 及 `tests/CMakeLists.txt:1134-1225`）。**不再单独排期重复开发 M1**。
> - **M3（多权重层材质混合 + Terrain Virtual Texture）**：**已在主线落地运行**（`TerrainVirtualTextureSubsystem`、BC1sRGB/BC3Unorm 压缩缓存、4×4 相位抖动波前聚合 feedback、8 层成对权重采样与三平面悬崖投影，供 Deferred 与 Path Tracing 共用）。
> - **M2（GPU 程序化高度页→Cluster 生成 / 运行时地形雕刻）与 M4（无顶点虚拟位移 Cluster + 连续 Morph）**：**明确判定暂不排期（Deferred / Do Not Schedule）**。当前离线分区域烘焙 + `METALLIC_lockMeshletLODBoundary` + 方向光遮挡体感知区域流式（`viewAndDirectionalCasters`）+ `TerrainVirtualTexture` + 独立 CPU `TerrainHeightField`（`MTHF` v1）已完整覆盖 256 m–1 km 静态/DCC 地形的统一剔除、VBuffer、VSM、Lumen、PT 与碰撞/放置需求；仅当产品明确要求"运行时交互雕刻"或">4–8 km 程序化大世界且静态 cook 体积/驻留不可接受"时，才按第 5 节终止/重启条件重新立项。
> - **边界声明**：本分析与 `Documentation/UnrealLandscapeResearch.md` 同步更新；全过程**不改动**现有 Full/Mini 场景的 `.meshstream.bin` cook 格式（V9）、内存预算或默认渲染管线（满足 Issue #32 AC5）。

---

## 1. 背景与历史上下文

本文件最初建档于 `014a50cf`（2026-08-14，后于 `cd88676e` 清理），当时 Metallic 存在两条割裂路径：有完整 OpenPBR 延迟着色但无 LOD/流式的 `GPUDrivenDeferred`，以及有 DAG-cut/流式/CLAS 但只输出调试色的 `GPUDrivenStreamAsset`。此后主线完成了流式 VBuffer 统一、混合软硬光栅、分区域流式地形、8 层材质与 Terrain VT 落地。

本文档按 `origin/modernization`（`32122874`）逐行核对源码，完成以下重基线工作：

1. 核对当前统一流式管线对地形的**已有支撑项**与**真实残余缺口**（全部附 `file:line` 证据）；
2. 逐条标出旧版文档中**已被主线演进取代的判断**；
3. 给出基于现行无改动工具链的**最小探针方案**（高度场切片 → `.meshstream.bin` → 与普通网格同图渲染），明确接缝、裙边、误差度量、cook 报告、首帧与连续飞行对照，以及**终止/重启 M2 的量化条件**；
4. 明确 Metallic 地形与 Unreal Engine 5.6 Landscape 的**渲染管线 vs 编辑器/DCC 工具链可比边界**。

---

## 2. 当前统一流式管线对地形的支撑项与缺口（逐条 `file:line` 核对）

### 2.1 已有支撑项（已落地于 `origin/modernization` `32122874`）

| 能力域 | 现状结论 | 源码 `file:line` 证据 |
|---|---|---|
| **统一流式 Visibility Buffer 与混合光栅** | 已完成。普通网格与流式地形共用同一 `VisibilityBufferPass`：双阶段早/晚剔除、两阶段 HZB 构建、SW compute + HW mesh shader 混合光栅输出统一 `visibilityId` 与 reversed-Z 深度，并由统一延迟 OpenPBR 解码着色 | `Source/Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp:960-1120`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/HardwareRaster.slang:18-149`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/SoftwareRaster.slang:18-81`；`Shaders/Features/VisibilityBuffer/VisibilityHybridRaster.slang:30-180`；`Shaders/Features/VisibilityBuffer/VisibilityBufferDeferred.slang:83-180`；`Shaders/Modules/VisibilityBufferSurfaceDecode.slang:67-232`；`Shaders/Features/VisibilityBuffer/VisibilityBufferShading/StreamDecode.slang:97-388` |
| **GPU DAG-cut LOD 与屏幕投影误差度量** | 已完成。离线 `clod` 构建 cluster LOD DAG（`maxQuadricError` + 细化关系），运行时 GPU BVH frontier / 持久化遍历按 `meshletLodProjectedError > lodPixelError`（默认 `1.5` display px，换算至内部渲染像素）做自适应 DAG-cut，支持 RT 滞回与离屏缩放 | `Source/Runtime/Scene/scene.cpp:1126-1144,1197,1729-1884`；`Shaders/Modules/GPUDriven/MeshletLODMetric.slang:12-60`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/LODFrontier.slang:16-70,281-494`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/PageRequests.slang:142-215`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/TraversalSelection.slang:11-86`；`Source/Runtime/Render/Streamer/MeshletStreamRuntimeCommands.cpp:1211-1213` |
| **实例 + Cluster 级视锥 / 法线锥 / 两阶段 HZB 遮挡剔除** | 已完成。流式 cluster 在 `loadStreamRasterClusterForCull` 与 `streamClusterCullMain` 中执行视锥球体剔除、法线锥背面剔除与两阶段 HZB 遮挡剔除（Early 测上一帧 HZB 并标记 `retryLate`，Late 测当前帧 HZB），而非旧文档所述"遍历无 HZB" | `Shaders/Features/GPUDriven/GPUDrivenStreamAsset/RasterCluster.slang:393-440`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/CameraCulling.slang:136-199,398-455`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/ClusterCulling.slang:166-259`；`Shaders/Modules/GPUDriven/GPUDrivenCullingCommon.slang:158-216` |
| **页流式驻留、终端回退锁定与预算淘汰** | 已完成。`.meshstream.bin` V9 页缓冲按 256B 对齐分配，支持屏幕收益/字节排序、受预算保护的淘汰、`LockedFallback` 终端根页锁定防 pop、以及 `compactPositions` / `compactShading` 解码压缩 | `Source/Runtime/Scene/MeshletStreamAsset.h:16-25,122-215`；`Source/Runtime/Scene/MeshletStreamAsset.cpp:46-65`；`Source/Runtime/Render/Streamer/MeshletStreamResidency.cpp:25-59,819-960,1933-1995`；`Source/Runtime/Render/Streamer/MeshletStreamRuntime.h:592-652` |
| **高度场离线转 glTF + 边界锁 + 外围裙边 + 同图普通道具** | 已完成。`BuildTerrainMesh.py` 支持 OpenEXR 高度场转 Y-up 网格、解析法线/切线、可选 `--skirt-depth` 外围裙边、按 `--tiles-per-axis` 切块并写入 `METALLIC_lockMeshletLODBoundary`；`scene.cpp` 在 CLOD 简化期锁定全部开放边界顶点防跨块裂纹；`BuildTerrainVSMSample.py` 将不透明普通网格（塔/桥/岩石/植被原型）合入同一 glTF 与 `.meshstream.bin` | `Tools/BuildTerrainMesh.py:48-543`；`Source/Runtime/Scene/GeometryAttributes.h:20`；`Source/Runtime/Scene/GeometryAttributes.cpp:23-24`；`Source/Runtime/Scene/scene.cpp:1268-1287,4817`；`Tools/BuildTerrainVSMSample.py:99-223`；`cmake/TerrainVSMSamples.cmake:1-137` |
| **分区域独立烘焙与方向光遮挡体感知区域流式** | 已完成。`BuildTerrainRegions.py` 与 `BuildAncientRiftValleySample.py` 支持将 2049²（1 km×1 km）世界拆分为 4×4 独立 region（每 region 4×4 边界锁定 tile），由 `MetallicMeshletCook` 打包为统一 `.meshstream.bin` + `.meshstream.regions.json`；`StreamerSubsystem` 支持 `distance` 与 `viewAndDirectionalCasters` 两种区域驻留策略（保留远程投射日影的山脊 region），`MeshletStreamRuntime::updateRegionSelection` 原子切换终端根集合 | `Tools/BuildTerrainRegions.py:1-260`；`Tools/BuildAncientRiftValleySample.py:24-129`；`Source/Runtime/Scene/MeshletStreamAsset.cpp:4240-4360`；`Source/Runtime/Render/Streamer/StreamerSubsystem.cpp:42-173`；`Source/Runtime/Render/Streamer/MeshletStreamRuntimePasses.cpp:1347-1415`；`Source/Runtime/Render/RenderSample.cpp:1408,1566-1620`；`cmake/AncientRiftValleySample.cmake:1-120` |
| **VSM 虚拟阴影图与 Shadow LOD** | 已完成。`Pipelines/Samples/gpu_driven_terrain_vsm.metallic_graph.json` 将 `VBuffer`、`Shadows`（`VirtualShadowMapLightsPass`）与 `Deferred` 串在同一图内，支持 `shadowLOD`、`shadowLODErrorTexels`、`shadowLODSmartBias` | `Pipelines/Samples/gpu_driven_terrain_vsm.metallic_graph.json`；`Source/Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapLightsPass.cpp:204-209,411-418`；`Source/Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapPass.cpp:41-46,199-204` |
| **多层地形材质混合 + Terrain Virtual Texture（M3）** | 已完成。支持 8 层 OpenPBR 材质（两张 RGBA 权重图经 `loadPairedTerrainWeights` 同步 mip 采样 + 三平面悬崖 + 悬崖噪声），并已落地完整 Terrain VT：128 px 页 + 4 px gutter（136×136 物理槽）、11×15 图集（165 槽，5 固定粗页 + 160 流式槽）、BC1sRGB/BC3Unorm 块压缩烘焙、4×4 相位抖动波前聚合 feedback、GPU 压缩与 4 槽异步回读、退休保护槽位淘汰，由 Deferred 与 Path Tracing 共享 | `Source/Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.{h,cpp}`；`Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureCache.h:17-271`；`Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureResidency.h:16-278`；`Shaders/Modules/TerrainVirtualTextureLayout.slang:6-44`；`Shaders/Modules/TerrainVirtualTexture.slang:41-230`；`Shaders/Features/VisibilityBuffer/TerrainVirtualTextureBake.slang:28-150`；`Shaders/Features/VisibilityBuffer/TerrainVirtualTextureFeedback.slang:18-40`；`Shaders/Modules/SceneSurface/TerrainWeightSampling.slang:15-72`；`Shaders/Modules/OpenPBRSurface.slang:922-990`；`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePass.cpp:512-522,1187-1230` |
| **独立 CPU 高度场查询（碰撞 / 拾取 / 相机避让 / 角色贴地）** | 已完成。`BuildTerrainMesh.py` 导出 `MTHF` v1 二进制高度场；`TerrainHeightField` 提供精确三角化采样、解析法线与网格 DDA 射线求交，已接入 `SceneDocument`、编辑器视口与 `CharacterRigSubsystem` | `Tools/BuildTerrainMesh.py:289-296`；`Source/Runtime/Scene/TerrainHeightField.h:30-67`；`Source/Runtime/Scene/TerrainHeightField.cpp:15-260`；`Source/Runtime/Scene/SceneDocument.cpp:3281`；`Source/Runtime/Render/Subsystem/CharacterRigSubsystem.h:473-474` |
| **Cluster 光线追踪（CLAS / BLAS / TLAS）** | 已完成。`VisibilityBufferPass` 在 `streamEnabled_` 下发布 `streamRuntime_->accelerationStructure()`，与早期剔除并行构建 TLAS，并支持 GPU/紧凑 CLAS 池与 `enableClusterRtx` | `Source/Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp:964-965,1051-1055`；`Source/Runtime/Render/Streamer/MeshletStreamRuntime.h:608-627`；`Source/Runtime/Render/Streamer/MeshletStreamCLASPool.cpp:321-339,723-857`；`Source/Runtime/Render/Streamer/MeshletStreamGPUCLASPool.cpp:646-734` |
| **端到端 CMake 烘焙目标与自动化回归套件** | 已完成。包含 P0/P1/VSM/4×4/8×8/16×16/多层/双区域/`AncientRiftValley` 2×2 与 4×4 烘焙目标，及接缝混合 LOD、区域根交接、多层 AOV 精度、三平面悬崖和远程日影回归 | `Tools/CMakeLists.txt:25-256`；`tests/CMakeLists.txt:1087-1231`；`Tools/Perf/PrepareTerrainStreamingAcceptance.py`；`Tools/Perf/VerifyTerrainStreamingRegression.py`；`Tools/Perf/TerrainRegionStreamingAcceptance.py`；`Tools/Perf/TerrainLayerAcceptance.py`；`Tools/Perf/AncientRiftValleyAcceptance.py`；`Tools/Perf/AncientRiftValleyWorldAcceptance.py`；`Tools/Perf/AncientRiftValleyCliffAcceptance.py` |

### 2.2 当前真实残余缺口（按影响归类，附 `file:line` 证据）

| 缺口项 | 源码 `file:line` 证据 | 对地形的实际影响 | 处置建议 |
|---|---|---|---|
| **G1：无 GPU 程序化页生成源与运行时高度场编辑（M2 未实现）** | `Source/Runtime/Render/Streamer/MeshletStreamPageLoader.h:37-44`；`Source/Runtime/Render/Streamer/MeshletStreamRuntime.cpp:296` | `MeshletStreamPageLoader` 仅从离线 `.meshstream.bin` 读取预烘焙页，驻留管理器无 GPU compute 页生产 hook；修改高度场需重新运行离线工具链 + `MetallicMeshletCook`，不支持运行时雕刻 | **暂不排期（Deferred）**；保持离线 DCC→cook 流程，按 §5.5 条件决定是否重启 |
| **G2：无无顶点虚拟位移 Cluster 与连续 LOD Morph（M4 未实现）** | `Shaders/Features/VisibilityBuffer/VisibilityBufferShading/StreamDecode.slang:56-60,247-266`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/HardwareRaster.slang:93-97` | 地形顶点（float3 位置 + 法线/切线/UV）显式存储在几何页中，而非光栅/着色双端采样高度纹理；LOD 切换为离散 DAG-cut（无双 mip morph） | **暂不排期（Deferred）**；离散 DAG-cut 在 `lodPixelError ≤ 1.5 px` 下已满足无跳变验收 |
| **G3：分区域地形打包强制未压缩页（`None`）** | `Source/Runtime/Scene/MeshletStreamAsset.cpp:4242-4246,4321-4324`；对比 `Source/Tools/MeshletCookMain.cpp:323`（普通资产默认 `Reference` 压缩） | `packCookedTerrainRegions` 拒绝 `ByteRle` / `GPUTiles` / `Reference` 压缩，导致多区域地形的磁盘与上传体积高于普通压缩场景 | 后续若世界规模扩展超过 1 km，可作为独立小优化支持 `Reference` 区域重基打包（不改 V9 格式） |
| **G4：`METALLIC_lockMeshletLODBoundary` 阻断跨 Tile 最粗 LOD 合并并抬高终端根页数** | `Source/Runtime/Scene/scene.cpp:1268-1287`；`Source/Tools/MeshletCookMain.cpp:92-160` | 每个 tile 独立锁定全部开放边顶点，虽然零裂缝且无需内部裙边，但每个 tile 边界顶点在所有 LOD 都不可塌缩，导致最粗 LOD 仍保留较多边界三角形并推高 `terminalPageCount` / `belowMaxLodRootBytes` | 维持现有边界锁契约以确保零裂缝；大世界通过 `streamRegions` 动态卸载远区终端根控制常驻内存（`Source/Runtime/Render/Streamer/StreamerSubsystem.cpp:137-173`） |
| **G5：裙边仅覆盖外围边界，且单面高度场依赖 `doubleSided: true` 防掠射日影漏光** | `Tools/BuildTerrainMesh.py:199-258,317-325`；`Tools/BuildAncientRiftValleySample.py:59`（`skirt_depth=0.0`）；`Tools/BuildTerrainVSMSample.py:171-172`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/RasterCluster.slang:403` | `doubleSided: true` 防止低角度太阳在单面开放高度场背侧漏光，但同时使 `Shaders/Features/GPUDriven/GPUDrivenStreamAsset/RasterCluster.slang:403` 跳过 cluster 法线锥背面剔除，增加背坡光栅提交量 | 对开放高度场属于可接受权衡；若后续需优化背坡光栅开销，可考虑仅对阴影阶段双面或为高度场底壳提供代理闭合 |
| **G6：通用各向同性 QEM 误差（无高度场陡崖专用误差度量）** | `Source/Runtime/Scene/scene.cpp:1126-1144,1197,1761-1770`；`Asset/Terrain/AncientRiftValley/Verification.json:60-65`（坡度 p90=73.7°、p99=82.0°） | 离线误差取自 `clod` 三维 QEM + 0.5 法线/UV 权重，未对垂直高度差或极陡悬崖加权；悬崖细节更依赖较小的 `lodPixelError` 与三平面材质投影 | 现有 `lodPixelError` + 三平面悬崖材质已通过 `AncientRiftValleyCliffAcceptance.py`；无需更改通用 `clod` 管线 |
| **G7：延迟解码按实例读取材质索引，未使用 cluster 级 `materialIndex`** | `Shaders/Modules/VisibilityBufferSurfaceDecode.slang:209`；`Shaders/Features/VisibilityBuffer/VisibilityBufferShading/StreamDecode.slang:338`；对比 `Source/Runtime/Scene/MeshletStreamAsset.h:204` | 多层地形只能通过同一材质内的权重图混合 / Terrain VT 表达，无法在单个 primitive 内按 cluster 切换不同材质定义 | 符合地形单材质 + 权重层混合模型（亦对齐 UE 5.6 Surface 域材质做法），无需改动普通场景解码热路径 |
| **G8：Terrain VT 虚拟分辨率与槽位固定为 4096² / 8-bit 槽位，且仅覆盖朝上正面** | `Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureResidency.h:17-30`；`Shaders/Modules/TerrainVirtualTextureLayout.slang:6-15`；`Shaders/Modules/OpenPBRSurface.slang:925,939`；`Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureCache.h:202-253` | `kMip0Pages=32` × `128 px` = `4096×4096` 虚拟纹素（1 km 世界约 24.4 cm/纹素），165 物理槽、单 `sourceMaterial`、全量主机上传 `TerrainHeightField` 缓冲；背面或垂直裙边（`geometryNormalWS.y <= 0`）回退至实时多层采样 | 满足 256 m–1 km 场景；超过 2–4 km 时需引入自适应/分块页表（16-bit 槽位编码），而非当前阻塞项 |
| **G9：CLAS 顶点位置未量化** | `Source/Runtime/Render/Streamer/MeshletStreamCLASPool.cpp:321,723,828`；`Source/Runtime/Render/Streamer/MeshletStreamGPUCLASPool.cpp:646,704` | `positionTruncateBitCount = 0`（保持 float32 坐标），高密度地形启用 `enableClusterRtx` 时 CLAS 显存占用偏大 | 属于通用 RT 显存优化项，不构成地形管线架构阻断 |

---

## 3. 旧版可行性文档中已被取代的判断（`014a50cf` / `cd88676e~1` → `32122874`）

| 旧版文档判断（`014a50cf`） | 现行 `origin/modernization`（`32122874`）核对事实 | 源码 `file:line` 证据 |
|---|---|---|
| "`GPUDrivenStreamAsset` 光栅侧是玩具级的，只输出调试颜色，无 visibility buffer、无属性、无材质、无 HZB 遮挡"（旧 §1、§2.2） | **已彻底取代**。流式资产已完全合入 `VisibilityBufferPass`，支持两阶段实例 + cluster HZB 遮挡、SW/HW 混合光栅输出 `visibilityId`，并由 `VisibilityBufferSurfaceDecode` 解码完整位置/法线/切线/UV 进入 OpenPBR 延迟着色 | `Source/Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp:960-1120`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/HardwareRaster.slang:18-149`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/SoftwareRaster.slang:18-81`；`Shaders/Modules/VisibilityBufferSurfaceDecode.slang:67-232` |
| "`GPUDrivenDeferred` 没有 DAG-cut LOD 和流式，全部 meshlet 都参与光栅"（旧 §1、§2.1） | **已彻底取代**。`VisibilityBufferPass` + `VisibilityBufferDeferred` 原生消费 `MeshletStreamRuntime` 的 DAG-cut active groups 与驻留页缓冲 | `Source/Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp:1041-1086`；`Shaders/Features/VisibilityBuffer/VisibilityBufferDeferred.slang:112`；`Shaders/Features/VisibilityBuffer/VisibilityBufferShading/StreamDecode.slang:97-388` |
| "流式路径没有任何视锥/HZB 剔除，纯 LOD 遍历"（旧 §2.2、§2.3） | **已彻底取代**。流式路径具备实例级与 cluster 级视锥、法线锥及两阶段 HZB 遮挡剔除，并支持需求侧视锥裁剪 | `Shaders/Features/GPUDriven/GPUDrivenStreamAsset/RasterCluster.slang:393-440`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/CameraCulling.slang:136-199,398-455`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/ClusterCulling.slang:166-259` |
| "`.meshstream.bin` 为格式 v7，需 `Metallic --build-meshstream`；纯 HW mesh shader，无 SW 光栅器"（旧 §2.2、§3） | **已彻底取代**。格式已演进至 **V9**（含 `reservedClusterRefOffset` 细化表、`Reference` 压缩、紧凑法线/切线），提供独立 `MetallicMeshletCook` CLI（含 `--inspect` / `--report` / `--lod-diagnostics` / `--validate-attributes`）；光栅已升级为 **SW compute + HW mesh shader 混合光栅** | `Source/Runtime/Scene/MeshletStreamAsset.cpp:49-55`；`Source/Tools/MeshletCookMain.cpp:322-367`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/SoftwareRaster.slang:18-81`；`Shaders/Features/VisibilityBuffer/VisibilityHybridRaster.slang:30-180` |
| "M1 需改造 C++ 离线 builder 增加高度场 primitive、固定 8×8 quad cluster、每 cluster 外扩裙边、手写高度差误差与四叉树"（旧 §5.2） | **已被更简洁的实践取代**。主线并未给 C++ cooker 发明专用高度场 primitive，而是用 `BuildTerrainMesh.py` 生成标准 glTF + `METALLIC_lockMeshletLODBoundary` 边界锁 + 外围裙边，直接复用通用 `clod` 与 `MetallicMeshletCook`，零 C++ 渲染分支即完成同管线合流与 16-region 流式 | `Tools/BuildTerrainMesh.py:130-543`；`Source/Runtime/Scene/scene.cpp:1268-1287`；`Tools/BuildTerrainRegions.py:1-260` |
| "M3 权重层 VT 尚未开工（大工程量）"（旧 §1、§5.5） | **已落地**。`TerrainVirtualTextureSubsystem` + BC1/BC3 烘焙 + feedback 压缩 + 4 槽回读 + Deferred/PT 采样均已实现并有注册样例 `gpu-driven-ancient-rift-valley-4x4-daylight-vt(-bc)` | `Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureCache.h:17-271`；`Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureResidency.h:16-278`；`Shaders/Features/VisibilityBuffer/TerrainVirtualTextureBake.slang:28-150`；`Source/Runtime/Render/RenderSample.cpp:1610-1620` |
| "M1 完成后顺推 M2（GPU 程序化 cluster 生成）作为推荐目标态"（旧 §1、§5.3、§8） | **结论调整为暂不排期**。离线分区域 `.meshstream.bin` + 边界锁 + `viewAndDirectionalCasters` 区域流式 + `TerrainVirtualTexture` 已覆盖当前项目全部渲染/演示目标，且不增加驻留器复杂度或 Full/Mini 回归风险；M2 改为按需触发（见 §5.5） | `Tools/Perf/AncientRiftValleyWorldAcceptance.py:193-242`；`Source/Runtime/Render/Streamer/StreamerSubsystem.cpp:137-173` |
| "`UnrealLandscapeResearch.md` §9 建议：不采用烘焙静态网格，改为复刻 UE 5.6 5×5 tile culling 独立路径"（旧 UE 报告 §1、§5.4、§9） | **已彻底取代**。Metallic 已验证：在统一流式 VBuffer 架构下，地形以分区域边界锁定 `.meshstream.bin` 进入统一 cluster 管线（与 UE Nanite Terrain 思路一致，并叠加 Metallic 的 `viewAndDirectionalCasters` 区域流式与 Terrain VT），远优于维护第二套 5×5 tile 光栅/阴影/RT 路径 | `Tools/Perf/VerifyTerrainStreamingRegression.py:233-309`；`Tools/Perf/AncientRiftValleyWorldAcceptance.py:193-242` |

---

## 4. 与 Unreal Engine 5.6 Landscape 的可比边界（渲染管线 vs 编辑器工具链）

在评估 Metallic 地形能力或规划后续投入时，必须严格区分**渲染管线能力**与**编辑器/DCC 资产 authoring 工具链**，避免将编辑器生态需求误判为渲染管线缺口：

| 维度 | 所属边界 | UE 5.6 Landscape 能力 | Metallic 当前状态（`32122874`） | 是否纳入渲染管线目标 |
|---|---|---|---|---|
| **GPU-Driven 剔除与混合光栅** | 渲染管线 | Nanite 两阶段 HZB + HW/SW 光栅（或经典 4×4 quad tile 视锥剔除） | 统一两阶段实例 + cluster HZB + 法线锥 + SW/HW 混合光栅（`Source/Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp:960-1120`） | **是（已对齐）** |
| **层级 LOD 与无缝接缝** | 渲染管线 | Nanite DAG-cut + 裙边；经典路径连续 morph + `EdgeLOD` | `clod` DAG-cut + `METALLIC_lockMeshletLODBoundary` + 外围裙边（`Source/Runtime/Scene/scene.cpp:1268-1287`） | **是（已对齐，无连续 morph）** |
| **分区域流式与阴影一致性** | 渲染管线 | World Partition `ALandscapeStreamingProxy` + VSM | `streamRegions` + `viewAndDirectionalCasters` 远程日影区域保留 + VSM（`Source/Runtime/Render/Streamer/StreamerSubsystem.cpp:137-173`） | **是（已对齐）** |
| **多层材质混合与虚拟纹理** | 渲染管线 | Surface 域材质 + 4 层/张权重纹理 + RVT（65536² / 16-bit 页表） | OpenPBR 8 层权重采样 + 三平面悬崖 + Terrain VT（4096² / BC1sRGB+BC3Unorm，Deferred+PT 共用） | **是（已对齐；大世界尺幅待按需扩页表）** |
| **高度场物理/查询解耦** | 渲染/场景边界 | 独立 Chaos `FHeightField`（不依赖 Nanite 网格） | 独立 CPU `TerrainHeightField`（`MTHF` v1）供拾取、相机避让、角色贴地（`Source/Runtime/Scene/TerrainHeightField.cpp:103-260`） | **是（已对齐）** |
| **非破坏性编辑层 / 笔刷雕刻 / GPU 层合并 RT** | **编辑器/DCC 工具链** | `LandscapeEditLayers`（多编辑层、GPU RDG 合并、9 邻缝合、异步回读） | **不内置**；由 Houdini 等 DCC 导出 EXR 高度/权重与 `TerrainAsset.json` 清单（`Asset/Terrain/AncientRiftValley/TerrainAsset.json`） | **否（属于 DCC/编辑器范畴）** |
| **地形洞（Visibility Mask）与样条变形** | **编辑器/DCC 工具链** | `__LANDSCAPE_VISIBILITY__` 阈值 2/3 + Marching Squares + Landscape Splines | 未内置编辑器雕刻洞/样条；离线网格导出阶段可裁剪无效 quad | **否（按需在 DCC 侧处理）** |
| **Grass Map 烘焙与 HISM 程序化植被散布** | **编辑器/PCG 工具链** | `FLandscapeGrassMapsBuilder` + `UHierarchicalInstancedStaticMeshComponent` | 仅提供原型放置样例（`Tools/BuildTerrainVSMSample.py:191-216`），非完整植被/PCG 编辑器 | **否（独立于地形几何管线）** |
| **World Partition HLOD 烘焙与异步 DDC Live Rebuild** | **编辑器/资产管理** | DDC 按 `NaniteContentId` 后台异步重建 | 离线 CMake / `MetallicMeshletCook` 显式构建与 `isCurrentForSource` 指纹校验 | **否（离线构建工作流已够用）** |

---

## 5. 最小探针方案与可复核验收规范（AC2 & AC3）

本节定义可直接复现、且**零改动现有 Full/Mini 场景 cook 格式、驻留预算或默认管线（AC5）**的最小探针闭环：从一个高度场切片生成 `.meshstream.bin`，与普通不透明网格同图渲染，并给出可复核的 cook 报告、接缝、裙边、误差度量、首帧/飞行视觉验收及**终止/重启条件**。

### 5.1 探针输入与端到端链路（复用主线现行工具）

推荐两组零侵入探针规格（均不触碰 `Asset/Zorah*` 等 Full/Mini 场景）：

1. **最小单切片 + 普通道具混排探针（256 m，4×4 边界锁 Tile + 外围裙边）**
   - **高度场输入**：`Asset/simple_terrain_height.exr`（单通道 float32 OpenEXR，`--horizontal-size 256 --height-scale 16 --skirt-depth 8 --tiles-per-axis 4`）。
   - **同图普通场景道具**：`Tools/BuildTerrainVSMSample.py` 自动向同一 glTF 追加 `Survey Tower`、`Bridge Deck`、`Bridge South Pier`、`Bridge North Pier` 4 个标准不透明网格实例与统一材质表（`Tools/BuildTerrainVSMSample.py:173-186`），确保地形与普通网格进入同一 `.meshstream.bin`、同一 `GPUScene` 与同一 `VisibilityBufferPass` / `VirtualShadowMapLightsPass` / `Deferred` 渲染图（`Pipelines/Samples/gpu_driven_terrain_vsm.metallic_graph.json`）。
   - **已有对应 CMake 目标**：`MetallicTerrainBlocks4x4VSMSample` / `MetallicTerrainBlocks4x4VSMSmoke`（`Tools/CMakeLists.txt:108-113`）。
2. **多区域 + 8 层材质探针（500 m 中央 2×2 切片自 `AncientRiftValley` 2049² 高度场）**
   - **高度场输入**：`Asset/Terrain/AncientRiftValley/Maps/Height.exr`（2049×2049，1000 m 世界中截取中央 1025×1025 切片即 `x1_z1`、`x2_z1`、`x1_z2`、`x2_z2` 4 个 region，每 region 4×4 tile，共享边界 1 采样点，`skirt_depth=0.0`，`Tools/BuildAncientRiftValleySample.py:47-109`）。
   - **已有对应 CMake 目标**：`MetallicAncientRiftValley2x2Sample` / `MetallicAncientRiftValley2x2Smoke`（`Tools/CMakeLists.txt:220-232`）。

**端到端最小探针命令（隔离输出至工作区外或临时 `build/` 目录，不入库）**：

```powershell
# 1. 高度场切片 -> 4x4 边界锁 glTF（含外围裙边与 MTHF v1 高度场）
E:\metallic\.venv\Scripts\python.exe -B Tools/BuildTerrainMesh.py `
  Asset/simple_terrain_height.exr `
  --output <probe_dir>/terrain_slice.gltf `
  --height-field-output <probe_dir>/terrain_slice.heightfield.bin `
  --horizontal-size 256 --height-scale 16 --skirt-depth 8 --tiles-per-axis 4

# 2. 合入普通场景不透明网格（塔 + 桥）与光照场景配置
E:\metallic\.venv\Scripts\python.exe -B Tools/BuildTerrainVSMSample.py `
  <probe_dir>/terrain_slice.gltf `
  Asset/Terrain/TerrainVSM.metallic_scene.json `
  Pipelines/Samples/gpu_driven_terrain_vsm.metallic_graph.json `
  <probe_dir>/terrain_probe.gltf `
  --height-field <probe_dir>/terrain_slice.heightfield.bin

# 3. 离线烘焙 .meshstream.bin 并产出可复核 cook 报告与属性/LOD 诊断
<build_dir>/Source/MetallicMeshletCook.exe `
  --source <probe_dir>/terrain_probe.gltf `
  --output <probe_dir>/terrain_probe.gltf.meshstream.bin `
  --report <probe_dir>/terrain_probe.cook.json `
  --validate-payloads --validate-attributes --lod-diagnostics
```

### 5.2 可复核 Cook 报告要求（页数、根集合、误差分布）

探针与既有 M1 样本均通过 `MetallicMeshletCook --report <json> --validate-payloads --lod-diagnostics`（`Source/Tools/MeshletCookMain.cpp:92-267,395-420`）产出机器可校验的 JSON 报告，并在分区域场景下附带 `.meshstream.regions.json`（`Source/Runtime/Scene/MeshletStreamAsset.cpp:4312-4325`）：

| 报告维度 | 必填字段（`MetallicMeshletCook` / `MeshletStreamAsset`） | 验收判据 |
|---|---|---|
| **格式与完整性** | `formatVersion == 9`、`status == "complete"`、`payloadValidation == "all-pages"` | 全页解码校验 0 错误；`--validate-attributes` 下 LOD0 拓扑与全 LOD 源属性校验通过 |
| **页数与层级分布** | `pages`、`groups`、`clustersAllLods`、`trianglesAllLods`、`levels[lod].{pages,clusters,triangles,storedBytes,deviceBytes}`、`maxPagePayloadBytes` | 满足 `pages == groups`；多级 LOD 呈单调收敛；单页设备字节可容纳于目标 `maxResidentBytes` |
| **根集合（Terminal Cut）** | `terminalPageCount`、`terminalPages`、`terminalPageBytesAligned256`、`rootCutAudit.{rootPages,rootBytes,rootClusters,rootTriangles,lod0RootBytes,belowMaxLodRootBytes,primitivesByRootBytes}`；分区域场景含 `.meshstream.regions.json` 每 region 的 `terminalPages`/`terminalBytes` | 终端根集合覆盖所有实例化 primitive；在受限页预算下满足 `terminalPageCount < maxResidentPages`（至少留出 1 页以上流式细节槽，如 4×4 紧张预算 `17 locked < 32 cap`，`Tools/Perf/VerifyTerrainStreamingRegression.py:17-18`） |
| **误差与简化停机分布** | `--lod-diagnostics` 输出 `depths[d].{inputGroups,simplifiedTriangles,terminalGroups,emptyResultGroups,noReductionGroups}`、`normalDifferences`、`uvDifferences`、`tangentSignDifferentVertices`；并可从 `.meshstream.bin` 的 `MeshletStreamLODLevelInfo::minMaxQuadricError` 与 `MeshletStreamGroupInfo::maxQuadricError`（`Source/Runtime/Scene/MeshletStreamAsset.h:96,105`）统计各 LOD 分位数（p50/p90/max） | `emptyResultGroups == 0`；无非有限误差或属性差分（`nonFiniteDifferences == 0`）；`tangentSignDifferentVertices == 0`（光滑高度场网格）；各 LOD `maxQuadricError` 随层级单调递增 |

### 5.3 接缝、裙边、误差度量与首帧/飞行验收定义

| 验收维度 | 契约定义 | 自动化复核方法（现行回归工具） | 通过阈值 |
|---|---|---|---|
| **接缝（Seam）** | 相邻 tile/region 在共享采样格点上精确重合，导出时写入 `METALLIC_lockMeshletLODBoundary: true`（`Tools/BuildTerrainMesh.py:476-477`），`Source/Runtime/Scene/scene.cpp:1268-1287` 对全部开放边顶点施加 `meshopt_SimplifyVertex_Lock` | `Tools/Perf/VerifyTerrainStreamingRegression.py:210-273`（4×4 `cap=32` 紧张预算跨缝飞行）与 `Tools/Perf/AncientRiftValleyAcceptance.py:115-153`（2×2 四象限交汇点） | 跨接缝混合 LOD 像素对存在（`opposingMixedLODPairs > 0` / 四条交汇边均 `mixed > 0`）且接缝空洞 `holes == 0`；`VBuffer.depth` 全部有限且位于 `[0, 1]` |
| **裙边（Skirt）** | 开放单块/分块外围按 `--skirt-depth` 向下挤出并赋独立朝外法线（`Tools/BuildTerrainMesh.py:199-258`），不污染顶面法线与切线；多区域内部无缝边界设 `skirt_depth=0.0` 并依赖边界锁；地形材质设 `doubleSided: true` 防掠射 VSM 漏光（`Tools/BuildTerrainVSMSample.py:171-172`） | `Tools/Perf/VerifyTerrainStreamingRegression.py:276-309`（3 个固定视角覆盖地形与普通道具，检查 `Shadows.shadows` 与 `Deferred.color`） | 地形占视口 ≥10%，`Deferred.color` 全有限无 NaN/Inf，`Shadows.shadows` 同时存在有效受光与阴影像素（`lit > 0 && shadowed > 0`），外沿无悬空漏光 |
| **误差度量与 LOD 稳定性** | 离线 `clod` QEM + 法线/UV 权重 `0.5` 生成 `maxQuadricError`（`Source/Runtime/Scene/scene.cpp:1197,1761-1770`）；运行时主视图按 `meshletLodProjectedError > lodPixelError`（默认 `1.5 px`）切分（`Shaders/Modules/GPUDriven/MeshletLODMetric.slang:12-41`），阴影按 `shadowLODErrorTexels`（默认 `1.0 texel`）切分 | `Tools/Perf/RunTerrainStreamingRegression.py`、`Tools/Perf/TerrainRegionStreamingAcceptance.py:163-290`、`Tools/Perf/AncientRiftValleyWorldAcceptance.py:118-236` | 每帧 `readiness.ready == true`（全部终端根锁定），`loadFailures == requestOverflows == 0`，`allocationFailures == allocationBudgetDeferrals`；跨区域切换连续无失覆盖，重绘对比 `changedShadowPixels == 0`、`commonWorldPositionMaxError <= 0.002` |
| **首帧与 TBN / 法线 / 材质对照** | 高度场解析法线（二阶单侧边界差分，`Tools/BuildTerrainMesh.py:162-171`）与 Gram-Schmidt 正交切线 + handedness（`Tools/BuildTerrainMesh.py:381-444`）经 `.meshstream.bin` 编码并在延迟阶段重建（`Shaders/Modules/VisibilityBufferSurfaceDecode.slang:159-208`） | `Tools/Perf/TerrainLayerAcceptance.py:30-35`（`baseColor` / `normalTexture` / `mappedNormal` / `shadingNormal` / `roughness` / `final`）与 `Tools/Perf/AncientRiftValleyAcceptance.py:156-242`、`AncientRiftValleyCliffAcceptance.py` | 相对解析高度场参考的 AOV 误差满足 `REFERENCE_TOLERANCE = 0.015`、接缝带 `REFERENCE_SEAM_TOLERANCE = 0.02`；Vulkan Validation 0 VUID（`validationMessages.count == 0`） |
| **与普通场景同图渲染** | 地形与普通不透明网格在同帧共用实例/cluster HZB、VBuffer、VSM 与 OpenPBR Deferred，互投/互接阴影 | `MetallicTerrainBlocks4x4VSMSample` + `VerifyTerrainStreamingRegression.py`（含塔/桥道具） | 地形与普通网格同帧无深度撕裂、无阴影断层、0 VUID |

> **既有 M1 自动化回归入口（可直接由验证环境复核，不提交生成产物）**：
> - `MetallicTerrainStreamingRegression`（4×4 `cap=32` 跨缝混合 LOD + 固定视角 VSM，`tests/CMakeLists.txt:1134-1135`）
> - `MetallicTerrain8x8StreamingRegression`（8×8 扩展路线，`tests/CMakeLists.txt:1136-1137`）
> - `MetallicTerrainRegionStreamingRegression`（双区域往返流式交接与内存回落，`tests/CMakeLists.txt:1162-1176`）
> - `MetallicTerrainMultilayerRegression`（多层材质 + TBN/法线参考对照，`tests/CMakeLists.txt:1160-1161`）
> - `MetallicAncientRiftValley2x2Regression` 与 `MetallicAncientRiftValley4x4Regression`（1 km 4×4 8 层材质 + 远程日影区域选择，`tests/CMakeLists.txt:1178-1225`）

### 5.4 终止条件（保持离线 `.meshstream.bin` 路线）与重启 M2/M4 触发条件

#### 终止条件（满足以下全部条目即维持现有离线分区域方案，**不立项 M2/M4**）

1. 目标场景均为 DCC 离线制作地形（无运行时交互雕刻/地形破坏需求）；
2. 探针及既有回归全部通过 §5.2–§5.3 验收（0 接缝空洞、0 LOD 跳变、0 TBN/法线异常、0 VUID、远程日影一致）；
3. 活跃工作集（可见区域 + 方向光遮挡区域的 `terminalPageBytesAligned256` 加上细节流式余量）可稳定落入目标 `maxResidentBytes`（当前 1 km 16-region 在 `256–512 MiB` 预算内稳定运行，`Tools/Perf/AncientRiftValleyWorldAcceptance.py:72`、`Tools/Perf/AncientRiftValleyCliffAcceptance.py:36`）；
4. 全过程保持 Full/Mini 场景（如 `MiniZorah` / `ZorahFull`）的 cook 格式 V9、默认驻留预算与默认渲染图零回归。

#### 重启条件（仅当出现下列任一硬性需求或突破阈值时，才允许另开 Issue 评估 M2 或相关增量优化）

| 触发场景 | 量化/产品门槛 | 优先最小增量方案（先轻后重） |
|---|---|---|
| **运行时地形编辑 / 动态弹坑 / 交互雕刻** | 产品明确需要运行期修改高度并实时同步几何、VSM 与碰撞 | 立项 **M2**：在 `MeshletStreamResidency` 增加 GPU compute 程序化页生产源（高度页驱动局部 cluster 页重生成 + 增量更新 `TerrainHeightField`） |
| **多区域地形磁盘/上传体积超标** | 区域世界扩展至 ≥4×4 km，未压缩 `.meshstream.bin` 成为磁盘/IO 瓶颈 | **无需 M2**：先解禁 `packCookedTerrainRegions` 的 `Reference` 压缩支持（消除缺口 G3，`Source/Runtime/Scene/MeshletStreamAsset.cpp:4242,4321`） |
| **超大世界终端根页膨胀** | 活跃视域 + 遮挡区域的边界锁定终端根页超过显存预算 25% | 先引入分区域远景合并 HLOD region 或缩小远区 tile 切分密度（缓解缺口 G4），再评估是否需要 M2/M4 |
| **Terrain VT 纹素密度不足** | 世界边长 >2 km 导致 4096² 虚拟分辨率单纹素 >50 cm | 扩展 `TerrainVirtualTextureResidency` 为 16-bit 物理槽与更大/分块虚拟页表（缓解缺口 G8），不耦合几何 M2 |

---

## 6. 关联文档

- `Documentation/UnrealLandscapeResearch.md`：UE 5.6 地形系统源码调研与同步更新后的 Metallic 路线结论（含渲染管线 vs 编辑器工具链边界）。
- `Documentation/MeshletPositionEncoding.md`、`Documentation/MeshletTangentFrames.md`：流式 meshlet 位置编码与切线帧规范。
- `Documentation/ZorahFullRootAudit.md`：通用 `.meshstream.bin` 终端根集合审计口径说明。
