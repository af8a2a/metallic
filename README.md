# Metallic

Metallic 是一个以 **C++23 + Slang + Vulkan** 为核心的实验性实时渲染框架。仓库包含可视化编辑器、数据驱动的 RenderGraph、面向 Bindless / 动态渲染 / Mesh Shader / Ray Query 的 RHI，以及路径追踪、实时 OpenPBR 光照、RTXDI、NRD 去噪、GPU-driven 可见性缓冲等内置渲染样例。

## 特性一览

| 领域 | 内容 |
| --- | --- |
| 编辑器 | SDL3 + Dear ImGui（docking）+ ImNodes；Viewport、Scene Browser、Inspector、Assets、Console、Profiler、NVML Monitor、Statistics 及独立 RenderGraph 编辑窗口 |
| RenderGraph | `.metallic_graph.json` 可序列化图资产、Pass 反射、活动子图裁剪、拓扑排序、自动屏障与 Bindless 描述符绑定 |
| RHI 与 Vulkan 后端 | RAII 设备与资源抽象；Volk、VMA、动态渲染、`VK_EXT_shader_object`、Timeline Semaphore 与版本化 Pipeline Cache |
| 场景与流送 | glTF/GLB 与 OpenUSD 导入；meshlet / LOD / cluster 离线构建（`MeshletStreamAsset`）与运行时异步分页驻留 |
| 光追与 GPU-driven | BLAS/TLAS、PTLAS、CLAS、Ray Query；两阶段 HZB 剔除、Visibility Buffer、材质分箱与 Mesh Shader 绘制 |
| 光照、降噪与超分 | 物理光照单位（lux/cd）、Cluster Light Grid、自动曝光、Lumen 风格 GI / SHaRC、VSM、NRD、Streamline DLSS |
| 性能分析与诊断 | Tracy CPU/GPU 时序、Nsight NVTX 标记、Nsight Graphics Capture、Aftermath GPU 崩溃转储 |

## 环境要求

- **操作系统与编译器**：Windows x64 + Visual Studio MSVC（在 x64 Developer PowerShell 中运行）
- **GPU 与图形 API**：支持 **Vulkan 1.3** 与 `VK_EXT_shader_object` 的显卡及驱动
- **构建工具**：CMake ≥ 3.27、Ninja、Git（含 submodule）
- **Shader 编译器**：Slang（默认位于 `External/slang`，或通过 `-DSLANG_ROOT=<path>` 指定）

## 快速开始

### 1. 获取源码与子模块

```powershell
git clone --recurse-submodules <repo-url>
cd Metallic
# 若已克隆但尚未初始化子模块：
git submodule update --init --recursive
```

### 2. 配置与构建

日常开发配置（`metallic-dev`，默认启用 glTF、DLSS 与 SHaRC）：

```powershell
cmake --preset metallic-dev
cmake --build --preset metallic-dev
```

带调试符号的优化构建（支持 Nsight Graphics Capture）：

```powershell
cmake --preset metallic-relwithdebinfo
cmake --build --preset metallic-relwithdebinfo
```

包含 OpenUSD、NRD 与测试目标的完整构建（首次需先构建预编译依赖包）：

```powershell
cmake --preset metallic-deps-debug
cmake --build --preset metallic-deps-debug
cmake --preset metallic-full
cmake --build --preset metallic-full
```

### 3. 运行编辑器与样例

```powershell
# 启动编辑器（默认打开 Sponza GI / 物理大气样例）
build-dev\Source\Metallic.exe

# 指定场景或冒烟运行一帧后退出
build-dev\Source\Metallic.exe --scene Asset/Sponza/glTF/Sponza.gltf
build-dev\Source\Metallic.exe --smoke-test
```

编辑器内置多组渲染样例（路径追踪、OpenPBR LookDev、RTXDI、GPU-Driven Visibility Buffer / Terrain 等），可在顶部菜单 **Built-in Sample** 中切换，也支持直接将 `.gltf` / `.glb` / `.usd` 场景或 `.metallic_graph.json` 管线资产拖入窗口加载。

构建 `MetallicPCGWorld` 后，在编辑器的 **File → Open Scene** 打开构建目录下的 `Asset/MeshletCache/AncientRiftValley4x4/ancient_rift_valley_4x4_wind_cloud.metallic_scene.json`，可观察局部云团和地面云影一起移动。在 **Runtime Settings → CloudView → Scene cloud settings** 中可调整风速和风向。

### 4. 运行测试

CPU 与工具链基础验证（无需可选闭源 SDK）：

```powershell
cmake --preset metallic-ci
cmake --build --preset metallic-ci
ctest --preset metallic-ci
```

## 许可证

Metallic 本体基于 [MIT License](LICENSE) 发布。`External/` 下的第三方依赖以及 `Shaders/Licenses/`、`Asset/` 中随附的着色器与模型资产受各自原始许可证约束，再分发或商用前请查阅对应目录下的版权与许可声明。
