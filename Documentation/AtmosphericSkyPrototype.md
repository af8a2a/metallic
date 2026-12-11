# 大气天空原型处置

[af8a2a/metallic#68](https://github.com/af8a2a/metallic/issues/68)：**退役 `modernization_/sky` 原型，不移植 `AtmosphericSkyPass`。** 旧分支唯一未合入的提交是 `0e4e16cf482340c7d09d95244f60b9bac6f72b6e`；它没有原样合入主线，也不需要为了退役而合入。

旧通道独立上传大气 LUT，并用自己的相机和太阳参数绘制全屏天空。旧 SuperSponza 样例只在背景像素合成大气，场景光照仍来自隐藏的 HDRI。主线用 [场景环境状态](../Source/Runtime/Environment/WorldEnvironment.h) 和 [EnvironmentLightingSubsystem](../Source/Runtime/Render/Subsystem/EnvironmentLightingSubsystem.cpp) 发布共享的大气资源，供实时和路径追踪渲染消费。不保留另一套参数和资源路径，也不迁移依赖原型图节点的 `atmospheric-sky` 无场景 demo 或 `gpu-driven-atmosphere` 样例。

## 替代入口

- **Built-in Sample → Sponza with GI / Physical Atmosphere**（`sponza-gi-atmosphere`）：默认样例，使用 [Sponza 场景](../Asset/Sponza/SponzaGIAtmosphere.metallic_scene.json) 和 [实时渲染图](../Pipelines/Samples/sponza_gi_atmosphere.metallic_graph.json)。
- **Built-in Sample → Physical Atmosphere / OpenPBR LookDev**（`physical-atmosphere-lookdev`）：使用 [LookDev 场景](../Asset/LookDev/PhysicalAtmosphere/PhysicalAtmosphere.metallic_scene.json) 和 [LookDev 渲染图](../Pipelines/Samples/lookdev_atmosphere.metallic_graph.json)。
- 有效场景可在编辑器 **Environment → Source** 中切换 `HDRI` 和 `Physical atmosphere`；`Background visible` 只控制背景可见性。参见 [编辑器环境控件](../Source/Editor/EditorApplicationPanels.cpp)。

## 回归入口

- [`render_graph_scene_realtime_gi`](../tests/rhi/RenderGraphTests.cpp) 检查默认 Sponza 样例的实时渲染图接线和场景的大气模式。
- [`physical_environment_render_graph_provider_scheduling`](../tests/rhi/PhysicalEnvironmentProviderTests.cpp) 检查环境资源提供者的渲染图调度；[`physical_environment_raster_pt_cases`](../tests/rhi/PhysicalEnvironmentRenderingTests.cpp) 覆盖实时和路径追踪输出，包括有限 HDR 值检查。
