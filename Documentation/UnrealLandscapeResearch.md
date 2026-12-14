# Unreal Engine 5.6 地形系统调研报告（已重基线，Issue #32）

> **更新结论与日期（2026-12-14，基线 `origin/modernization` `32122874`）**
>
> - **现行架构结论**：Metallic 已完成统一流式 Visibility Buffer（M0）、离线高度场→分区域边界锁定 `.meshstream.bin` 同管线渲染（M1）与 8 层权重混合 + Terrain Virtual Texture（M3）。**原 §9 提出的"独立 5×5 tile culling 路径、拒绝静态网格烘焙"建议已被主线实践彻底取代**。
> - **M2（GPU 程序化 cluster 生成 / 运行时编辑）与 M4（VHM 式无顶点位移 + 连续 morph）判定**：**暂不排期（Deferred / Do Not Schedule）**。对于静态/DCC 制作地形，离线分区域烘焙 + `METALLIC_lockMeshletLODBoundary` + `viewAndDirectionalCasters` 区域流式 + `TerrainVirtualTexture` + 独立 CPU `TerrainHeightField`（`MTHF` v1）已覆盖渲染管线核心需求，且不改动 Full/Mini 场景的 cook 格式、预算或默认管线。
> - **边界说明**：UE 5.6 Landscape 包含大量**编辑器/DCC 工具链能力**（非破坏性编辑层、GPU 笔刷层合并、地形洞/样条、Grass Map + HISM 植被、DDC 后台 live rebuild），这些能力明确位于 Metallic 渲染管线范围之外；渲染侧对比应聚焦于剔除、LOD、流式、阴影、虚拟纹理与查询解耦。
> - **详细支撑项/缺口清单、最小探针方案与重启条件**：见 `Documentation/TerrainMeshShaderFeasibility.md`。
> - **调研对象**：以下 §1–§8 的 UE 5.6 源码与常量引用保留自原始 `E:\UnrealEngine`（UE 5.6.1，BranchName `"UE5"`）调研记录；§9 已按 Metallic `origin/modernization`（`32122874`）重基线。

---

## 1. UE 5.6 地形架构摘要（历史参考）

UE 5.6 的地形（Landscape）并存 **三条渲染路径** 与一整套编辑器/世界分区工具链：

1. **数据模型**：源数据为每组件一张 BGRA8 纹理（uint16 高度存 R/G、法线存 B/A），完整 mip 链同时服务 LOD、碰撞与流式；权重纹理每纹素 4 层、每组件可多张。
2. **经典（非 Nanite）路径**：全局去重共享 4 字节网格坐标 VB（`x, y, subX, subY`），VS 采样高度纹理重构位置，CPU 计算连续 LOD 并通过双 mip morph + `EdgeLOD = max(CenterLOD, NeighborLOD)` 消除相邻组件裂纹。
3. **UE 5.6 Landscape GPU Culling（Tile Culling 路径）**：仅作用于 LOD0，将组件切分为 4×4 quad（5×5 顶点）tile，compute 逐 tile 视锥剔除（未做 HZB）+ `InterlockedAdd` 压缩 + indirect draw；VSM 或 Lumen GI 启用时关闭。
4. **Nanite 地形**：**并非运行时程序化位移**，而是在编辑器中将高度场导出为带外围裙边的静态网格并经标准 `NaniteBuilder` 烘焙；运行时即启用 Nanite 的 `UStaticMeshComponent`，渲染管线对地形几乎无感知，碰撞仍由独立的 Chaos heightfield 承担。
5. **Virtual Heightfield Mesh（VHM）**：实验性无网格路径，把高度场渲染进 RVT WorldHeight 页，配合 `HeightMinMaxTexture` 由 persistent-wavefront compute 遍历页表四叉树并写 VT feedback，最终走经典光栅 + VS 双 mip 位移（在 5.6 中并非 Nanite）。
6. **材质域简化**：UE 5.6 已移除 `MD_Landscape` 材质域，地形材质统一为普通 Surface 域材质 + 层混合节点。

---

## 2. UE 5.6 数据模型与编辑/碰撞（参考基线）

### 2.1 Actor / 组件层级与编码

- `ALandscape` / World Partition `ALandscapeStreamingProxy` → `ULandscapeComponent`（`Landscape.h:250`、`LandscapeStreamingProxy.h:18`、`LandscapeComponent.h:413`），每组件含 `NumSubsections ∈ {1, 2}`、`SubsectionSizeQuads ∈ {7, 15, 31, 63, 127, 255}`（`LandscapeConfigHelper.cpp:23-24`）。
- 高度纹理尺寸 `(SubsectionSizeQuads + 1) * NumSubsections`，uint16 高度量化 `ZScale = 1/128`、`MidValue = 32768`，法线存 B/A（`LandscapeDataAccess.h:13-59`）。
- 洞（holes）通过特殊权重层 `__LANDSCAPE_VISIBILITY__`（阈值 `2/3`，`LandscapeDataAccess.h:19`）同时驱动渲染 `OpacityMask` 与物理 `QF_NoCollision = 128`。
- 权重纹理每纹素 4 通道（`ULandscapeWeightmapUsage::NumChannels = 4`），编辑层上限 8（clamp 32，`LandscapeSettings.h:80`）。

### 2.2 编辑管线与碰撞解耦

- **编辑管线（属于编辑器工具链）**：雕刻/绘制修改激活编辑层的每组件纹理，再经纯 RDG 管线 `MergeEditLayersPS → StitchHeightmapPS → FinalizeHeightmapPS → GenerateMipsPS` 合并并异步回读（每批 ≤16 组件、≤1024 px，`LandscapeEditLayers.cpp:299-315,4869-5116`、`LandscapeEditReadback.cpp:52-181`）。
- **碰撞解耦（值得渲染引擎借鉴）**：每个渲染组件 1:1 对应 `ULandscapeHeightfieldCollisionComponent`，采样自 `CollisionMipLevel` 的 Chaos `FHeightField`（`LandscapeCollision.cpp:1105`），**与 Nanite/渲染网格完全解耦**。

---

## 3. UE 5.6 经典路径与 5.6 Tile GPU Culling 概要

- **经典路径**：共享 4B 网格坐标 VB + 每 LOD 一份 IB（`LandscapeRender.h:319-325`、`LandscapeRender.cpp:3320-3511`）；VS 从高度纹理双 mip 采样做连续 morph（`LandscapeVertexFactory.ush:641-701`），边缘取 `EdgeLOD = max(CenterLOD, NeighborLOD)`（`LandscapeVertexFactory.ush:102-122`）。
- **5.6 Tile GPU Culling**：`LandscapeCulling.cpp` + `LandscapeCulling.usf`，仅针对 LOD0、4×4 quad tile（5×5 顶点），按 `NeighborLODExtent` 膨胀 AABB 后做视锥剔除（无 HZB）并压入 indirect 实例缓冲；**VSM 或 Lumen GI 开启时禁用**（`LandscapeCulling.cpp:171-182`）——这一限制恰好凸显了将其独立引入全功能 VSM/Lumen 管线的维护成本。

---

## 4. UE 5.6 Nanite 地形（与 Metallic 现行路线最接近）

- **离线/异步烘焙为静态网格**：`MakeAsyncNaniteBuildData` / `ExportToRawMeshDataCopy`（`LandscapeEdit.cpp:4192-4252,4289+`）按组件导出带 `SkirtDepth` 裙边的网格并喂给 `NaniteBuilder`（`LandscapeNaniteComponent.cpp:235-612`）。
- **渲染管线零地形特化**：`Renderer/Private/Nanite/` 中仅存在 `EFilterFlags::Landscape` 显示过滤位（`NaniteCullRaster.cpp:3972-3974`）；剔除、两阶段 HZB、SW/HW 混合光栅、VSM 与着色全部复用普通 Nanite 管线。
- **材质与碰撞**：沿用 Surface 域材质 + 权重/RVT 采样；碰撞不依赖 Nanite 网格而由独立 heightfield 负责（`LandscapeNaniteComponent.cpp:551-558`）。

---

## 5. UE 5.6 RVT 与 Virtual Heightfield Mesh（VHM）要点

- **VT 核心结构**：`FVirtualTextureSystem` 管理 Space（每虚拟 mip 一级页表，16-bit 页表对应 ≤64×64 tile 池）、Physical Space（默认 64 MB 池、4 px 边框、二叉堆 LRU + residency mip bias）与 Feedback 闭环（子采样抖动写请求 → GPU 哈希压缩 → 8 槽 staging 环形回读 → 按优先级与帧预算节流生产，详见 `VirtualTextureSystem.cpp`、`VirtualTextureFeedbackResource.cpp`、`VirtualTextureCommon.ush`）。
- **RVT**：默认 256 px/页、256×256 tile 页表（65536²）、4 px 边框，将场景按正交页相机渲染后 BC 压缩入图集（`RuntimeVirtualTexture.h:29-38`、`RuntimeVirtualTextureRender.cpp:2034-2134`）。
- **VHM**：无顶点缓冲，引用 RVT `WorldHeight` 页 + `HeightMinMaxTexture` 保守裁剪界，compute 遍历页表四叉树同时写 VT feedback，VS 按 `SV_VertexID` 采样双 mip 高度位移（`VirtualHeightfieldMesh.usf:219-350`、`VirtualHeightfieldMeshVertexFactory.ush:73-149`）。

---

## 6. 草地与周边系统（编辑器/PCG 范畴）

- 草地由固定网格 VF 烘焙每组件 Grass Map 并异步回读，再按距离喂给 `UHierarchicalInstancedStaticMeshComponent`（`LandscapeGrass.cpp`、`LandscapeGrassWeightExporter.cpp:439-486`）。
- 非 Nanite VSM 缓存失效依赖 `WorldSpaceMipToMipMaxDeltas` 估计高度误差（`LandscapeRender.cpp:4633-4712`）。

---

## 7. UE 5.6 关键常数速查

| 项目 | 值 | UE 5.6 出处 |
|---|---|---|
| 高度格式 | uint16（R 高字节、G 低字节）；法线 B/A | `LandscapeDataAccess.h:38-59` |
| 高度量化 | `ZScale = 1/128`（128 级/米），`MidValue = 32768` | `LandscapeDataAccess.h:13-14,26-36` |
| XY 偏移量化 / 洞阈值 | `1/256` / `2/3` | `LandscapeDataAccess.h:16,19` |
| 组件网格 | `SubsectionSizeQuads ∈ {7,15,31,63,127,255}` × `NumSubsections ∈ {1,2}` | `LandscapeConfigHelper.cpp:23-24` |
| 每组件纹理尺寸 / 最大 LOD | `(SubsectionSizeQuads + 1) * NumSubsections` / `CeilLog2(SubsectionSizeQuads + 1) - 1` | `Landscape.cpp:707,1972` |
| 权重层 / 编辑层上限 | 4 层/纹素 / 8（clamp 32） | `LandscapeWeightmapUsage.h:17`、`LandscapeSettings.h:80` |
| LOD 分布 | `LOD0ScreenSize = 1.0`，`distribution = 2.0` | `LandscapeRender.cpp:1531-1553` |
| Tile 路径尺寸 / 最小 section | 4×4 quads（5×5 顶点）/ 31 quads | `LandscapeCulling.cpp:145-146` |
| 碰撞 quad flags | 材质 mask 63 / 边翻转 64 / 无碰撞 128 | `LandscapeHeightfieldCollisionComponent.h:180-185` |
| 编辑合并批次上限 | ≤16 组件、≤1024 px/批 | `LandscapeEditLayers.cpp:299-315` |

---

## 8. 渲染管线 vs 编辑器工具链边界（UE 5.6 对照 Metallic）

| 能力类别 | 具体内容 | 归属 | Metallic 定位 |
|---|---|---|---|
| **渲染管线核心** | 统一两阶段 HZB + 混合 SW/HW 光栅 + VBuffer + 延迟 OpenPBR + VSM + RT/CLAS + 分区域流式 + Terrain VT | 渲染引擎 | **已落地并持续维护**，统一走 `.meshstream.bin` cluster 管线 |
| **物理/场景查询解耦** | 独立 CPU heightfield（高度采样、法线、射线求交） | 场景/物理边界 | **已落地**（`TerrainHeightField`，`MTHF` v1） |
| **交互编辑与 authoring** | 编辑层 RDG 合并、实时笔刷雕刻、地形洞/样条、Grass Map + HISM 植被、DDC 异步重建 | 编辑器 / DCC 工具链 | **明确不纳入渲染管线范围**；由 Houdini 等 DCC 导出资产清单后离线 cook |

---

## 9. 与 Metallic 现状的重基线映射（`origin/modernization` `32122874`）

> 本节取代原 2026-08-14 版 §9（该版建议"不采用烘焙静态网格、独立复刻 5×5 tile culling 路径"）。

| 决策点 | UE 5.6 做法 | Metallic 现行落地架构（`32122874`） | Metallic 源码 `file:line` 证据 |
|---|---|---|---|
| **地形几何与渲染路径** | 经典路径（VS 采样高度）+ 5.6 Tile Culling（VSM/Lumen 时关闭）+ Nanite 烘焙静态网格 | **统一 Cluster 流式路径**（对齐 Nanite 地形）：OpenEXR 高度场离线转分块/分区域 glTF → 通用 `MetallicMeshletCook` 生成 `.meshstream.bin` V9，与普通场景完全共用剔除、混合光栅、VBuffer、VSM、Lumen 与 RT | `Tools/BuildTerrainMesh.py:130-543`；`Tools/BuildAncientRiftValleySample.py:47-129`；`Source/Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp:960-1120` |
| **剔除与光栅** | Nanite：两阶段实例/cluster HZB + SW/HW 光栅；5.6 tile 路径：仅视锥 | **已对齐 Nanite**：两阶段实例 + cluster HZB + 视锥 + 法线锥 + SW compute / HW mesh shader 混合光栅 | `Shaders/Features/GPUDriven/GPUDrivenStreamAsset/RasterCluster.slang:393-440`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/CameraCulling.slang:398-455`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/SoftwareRaster.slang:18-81`；`Shaders/Features/GPUDriven/GPUDrivenStreamAsset/HardwareRaster.slang:18-149` |
| **LOD 与无缝接缝** | 经典：连续 morph + `EdgeLOD`；Nanite：DAG-cut + 裙边 | `clod` 离散 DAG-cut（`meshletLodProjectedError > lodPixelError`）+ `METALLIC_lockMeshletLODBoundary` 边界顶点锁 + 可选外围裙边；连续 morph（M4）暂不排期 | `Source/Runtime/Scene/scene.cpp:1268-1287`；`Shaders/Modules/GPUDriven/MeshletLODMetric.slang:12-60`；`Tools/BuildTerrainMesh.py:199-258,476-477` |
| **区域流式与阴影一致性** | World Partition `ALandscapeStreamingProxy` + VSM | 分区域 `.meshstream.bin` + `.meshstream.regions.json`，`StreamerSubsystem` 按 `viewAndDirectionalCasters` 自动保留可见区与远程投射日影区，原子切换终端根页 | `Source/Runtime/Scene/MeshletStreamAsset.cpp:4240-4360`；`Source/Runtime/Render/Streamer/StreamerSubsystem.cpp:42-173`；`Source/Runtime/Render/Streamer/MeshletStreamRuntimePasses.cpp:1347-1415` |
| **材质层与虚拟纹理** | Surface 域材质 + 4 层/张权重纹理 + RVT（256 px 页、4 px 边框、BC 压缩） | OpenPBR 8 层成对权重采样 + 三平面悬崖 + `TerrainVirtualTextureSubsystem`（128 px 页 + 4 px gutter、4096² 虚拟空间、165 物理槽、BC1sRGB/BC3Unorm、4×4 相位抖动波前聚合 feedback），供 Deferred 与 PT 共用 | `Source/Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.cpp:10-61`；`Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureCache.h:17-271`；`Source/Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureResidency.h:16-278`；`Shaders/Modules/TerrainVirtualTexture.slang:41-230`；`Shaders/Modules/OpenPBRSurface.slang:922-990` |
| **碰撞与高度查询** | 独立 Chaos heightfield | 独立 CPU `TerrainHeightField`（`MTHF` v1），供拾取、相机避让、物体放置与角色贴地 | `Source/Runtime/Scene/TerrainHeightField.cpp:103-260`；`Source/Runtime/Scene/SceneDocument.cpp:3281`；`Source/Runtime/Render/Subsystem/CharacterRigSubsystem.h:473-474` |
| **运行时程序化生成 / 雕刻（M2）与无顶点位移（M4）** | RDG 编辑层合并 / VHM | **明确暂不排期（2026-12-14）**；触发重启条件与残余缺口（G1–G9）统一记录在 `Documentation/TerrainMeshShaderFeasibility.md` | `Documentation/TerrainMeshShaderFeasibility.md` §2.2、§5.4 |
