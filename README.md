# Metallic

<p align="left">
  <strong>简体中文</strong> | <a href="README_EN.md">English</a>
</p>

![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C?style=flat-square&logo=cplusplus)
![Vulkan 1.4](https://img.shields.io/badge/Vulkan-1.4%20%2B%20Shader%20Object-AC162C?style=flat-square&logo=vulkan)
![Slang](https://img.shields.io/badge/Shaders-Slang-4B32C3?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)

**Metallic** 是一个以 **C++23 + Slang + Vulkan 1.4** 为核心的现代实时渲染与离线参考统一实验框架。引擎围绕数据驱动的 **RenderGraph**、现代 Vulkan 1.4 RHI（`VK_EXT_descriptor_heap` / `VK_EXT_shader_object` / `VK_KHR_device_address_commands`）与 Meshlet 流送架构构建，集成了 **GPU-Driven Visibility Buffer、Lumen 风格实时 GI、Virtual Shadow Maps、OpenPBR 路径追踪、16.8M PPLL / 硬件 LSS 实时毛发、Separable Burley 次表面散射、Task/Mesh Shell-Fur、PCG 动态云影地形**，以及完整的 **GPU 角色蒙皮 / 稀疏形变 / SMP 布料物理与 3BA 软体动力学**管线。

<p align="center">
  <img src="Documentation/Showcase/hero_banner.jpg" alt="Metallic Renderer Showcase Hero Banner" width="100%">
</p>

---

## 渲染 Showcase

> 以下展示图均在 **NVIDIA GeForce RTX 5070 Ti** 上以 **1920×1080** 原生分辨率离线捕获自仓库内置样例，可通过对应命令在本地直接复现。

### 1. 旗舰肖像毛发、皮肤次表面散射与硬件 LSS 光追对比

<p align="center">
  <img src="Documentation/Showcase/01_groom_skinsss_vs_lss_pt.jpg" alt="Groom Real-Time Flagship vs Hardware LSS Path Tracing" width="96%">
</p>

- **左侧实时管线（`groom-realtime-strands-lumen-dlss`）**：`GroomSubsystem`（`.mgrm` v2）+ Task/Mesh Shader 16.8M 零拷贝 PPLL + DOM 自阴影与 Zinke Dual-Scattering 多散射 + XPBD 发丝物理与 7 原语解剖学防穿模 + **Separable Burley SkinSSS**（OpenPBR 双叶高光 / 绒毛 / 湿角膜 / 发际线暖红渗色 / 耳廓背光透射）+ Lumen 双向 GI + **DLSS-DLAA Post-Fringe**（`16.34 ms / 61.2 fps`，ROI 较 64 spp 硬件 LSS 光追参考达到 `23.04 dB` PSNR）。
- **右侧光追管线（`groom-pathtracing-lss-dlss-rr`）**：动态硬件 **Linear Swept Spheres (LSS)** BLAS 原地 Refit + OpenPBR/Chiang 6-Bounce 路径追踪 + **NVIDIA DLSS Ray Reconstruction**。

### 2. 内置技术展台画廊

| Sponza 实时 Lumen GI + VSM | 6 类 Chiang 2016 物理发质库 |
| :---: | :---: |
| ![Sponza Realtime GI and VSM](Documentation/Showcase/02_sponza_lumen_gi_vsm.jpg) | ![Groom 6-Archetype Hair Library](Documentation/Showcase/03_groom_hair_library.jpg) |
| **Lumen GI + VSM**（`sponza-gi-realtime` · `9.20 ms`）<br>Mesh Cards Surface Cache + Global Distance Field + Radiance Cache + 虚拟阴影贴图 | **Groom Hair Library**（`groom-hair-library` · `9.62 ms`）<br>23,040 根发丝同屏对比乌黑 / 栗棕 / 金发 / 铜红 / 银白 / 湿发物理吸收与双散射 |

| 4×4 km PCG 峡谷地形与动态体积云 | OpenPBR 路径追踪 + DLSS-RR |
| :---: | :---: |
| ![Ancient Rift Valley PCG Terrain and Volumetric Clouds](Documentation/Showcase/04_rift_valley_pcg_clouds.jpg) | ![ABeautifulGame OpenPBR Path Tracing + DLSS-RR](Documentation/Showcase/05_abeautifulgame_pt_dlss_rr.jpg) |
| **Ancient Rift Valley 4×4**（`gpu-driven-ancient-rift-valley-4x4-daylight` · `6.36 ms`）<br>GPU-Driven 异步 Meshlet 流送、Virtual Texturing、动态体积云与地面云影 | **ABeautifulGame OpenPBR**（`pathtracing-sample-dlss-rr` · `10.26 ms`）<br>多弹射玻璃折射、金属/石材 OpenPBR 材质与 Streamline DLSS-RR 实时降噪 |

| Task/Mesh Shader 实时 Shell-Fur 毛皮 | OpenPBR 物理织物与材质展台 |
| :---: | :---: |
| ![Shell-Fur VSM + Lumen GI](Documentation/Showcase/06_shell_fur_vsm_lumen.jpg) | ![OpenPBR Cloth & Fabric Library](Documentation/Showcase/07_openpbr_cloth_library.jpg) |
| **Shell-Fur VSM + Lumen**（`shell-fur-vsm-lumen-lookdev` · `12.86 ms`）<br>位置焊接平滑法线、层间微视差、随机早剔除 V-Buffer、World VSM 与 Lumen 间接光 | **OpenPBR Cloth Library**（`lookdev-cloth-library` · `15.29 ms`）<br>8 类织物绒毛（Fuzz）、丝绒、亚麻、镂空蕾丝、涂层面料与金属丝织锦对比 |

---

### 3. 运行时角色驱动、GPU 实时身材滑块与 SMP 软体物理

**[Gemini 行走样例](Asset/Characters/Gemini/README.md)** 随库提供蒙皮角色、4 层原生 3D Groom（无管芯发丝与眉睫）、19 项 OpenPBR 材质和一段原地行走循环。该角色二进制资产托管在 **Git LFS**（`Asset/Characters/**`），克隆后请确认已安装 `git-lfs` 并执行 `git lfs pull`。单独构建 `HighQualityCharacter` 目标后，从仓库根目录启动预设即可播放，也可以直接在 glTF 查看器中打开 [Gemini.glb](Asset/Characters/Gemini/Gemini.glb)。

```powershell
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiWalk.lookdev_preset.json
```

**[Lisbeth GF2 卡通渲染](Tools/ToonCharacter/README.md)** 可在 Codex 选择 `HighQualityCharacter - Lisbeth GF2 Toon` 启动。构建 `Metallic`、`LookDev` 或 `HighQualityCharacter` 时会用 Python 3 检查 93 项资产的 SHA-256。缺失或损坏时优先使用缓存，否则从 [GitHub Release](https://github.com/af8a2a/metallic/releases/tag/lisbeth-gf2-v1) 下载约 105.5 MiB。也可运行 `python -B scripts/InitializeProject.py` 提前安装，追加 `--check` 只做离线检查。自行修改资产时，可将 CMake 选项 `METALLIC_INITIALIZE_ASSETS_ON_BUILD` 设为 `OFF`，避免构建时恢复发行版。

> [!NOTE]
> 仓库内置 `CharacterRigSubsystem` 运行时、GPU DQS + 单 Pass 稀疏形变内核、编辑器 **`Character Rig`** 控制面板以及 `Tools/` 下的角色/服装/毛发转换工具链。下列对比图使用本地外部角色与服装资产，在 RTX 5070 Ti 旗舰管线（Lumen GI + SkinSSS + 3D Groom 发丝/眉睫 + DLSS-DLAA）上实时渲染。**这些对比图中的角色与服装保留在本地，CI 自动跳过依赖它们的测试。**

| GPU 实时身材 + 服装锁步滑块（M2.2） | 定制 SMP 服装链与 13 组形态耦合防穿透（M2.3） |
| :---: | :---: |
| ![GPU Lock-Step Body and Outfit Morphs](Documentation/Showcase/char_m22_morph_lockstep.jpg) | ![SMP Cloth 13-Capsule Anti-Penetration A/B](Documentation/Showcase/char_m23_smp_collision_ab.jpg) |
| **单 Pass 稀疏位置 + 有限差分法线形变**（`.mcmorph.bin`）<br>`Athletic / Baseline / Voluptuous` 28 项滑块实时同步驱动素体与全部服装槽位，零额外 Pass，精确维持逐顶点运动矢量与动态 CLAS | **子步 XPBD 弹簧-阻尼布料/藤蔓动力学 A/B 对比**<br>上：关闭身体碰撞（强背风下长裙穿入双腿）；下：开启 13 组形态耦合躯干/大腿/前臂胶囊体，零穿模且随身材滑块自动缩放 |

| Catwalk 原地慢走循环与 2-Bone Leg IK（M2.4） | CBBE 3BA 软体骨骼阻尼惯性弹簧（M2.4） |
| :---: | :---: |
| ![Catwalk Walk Loop with Leg IK and SMP](Documentation/Showcase/char_m24_walk_cycle.jpg) | ![3BA Soft-Body 5x Inertial Delta Heatmap](Documentation/Showcase/char_m24_softbody_heatmap.jpg) |
| **6 相位 CatwalkWalk 步态 + 高跟双模式**<br>解析双骨腿部 IK 脚掌贴地、8 字摆胯、待机重心与视线微动、3D Groom 头皮零回读随动及迈步裙摆防穿模 | **3BA 渐进胸链 + 臀/腹受控阻尼惯性（5× 差分热力图）**<br>自动识别 `L/R Breast01..03` / `NPC L/R Butt` / `NPC Belly`，与服装胸衣 100% 锁步，带解剖学包络限幅与腹式呼吸联动 |

---

## 性能实测参考（RTX 5070 Ti · 1920×1080）

| 管线样例（Built-in Sample） | 渲染特性 | GPU 帧时 | 等效帧率 |
| :--- | :--- | ---: | ---: |
| `gpu-driven-ancient-rift-valley-4x4-daylight` | 4×4 km PCG 地形流送 + VSM + 动态体积云与云影 | `6.36 ms` | `157 fps` |
| `sponza-gi-realtime` | Visibility Buffer + Lumen 风格实时 GI + VSM | `9.20 ms` | `109 fps` |
| `groom-hair-library` | 6 类 Chiang 发质库（23,040 根发丝 / 253K 线段） | `9.62 ms` | `104 fps` |
| `pathtracing-sample-dlss-rr` | `ABeautifulGame` OpenPBR 路径追踪 + DLSS-RR | `10.26 ms` | `97 fps` |
| `groom-realtime-strands-dlss` | 15K Groom 16.8M PPLL + SkinSSS + DLSS-DLAA | `11.45 ms` | `87 fps` |
| `shell-fur-vsm-lumen-lookdev` | Task/Mesh Shell-Fur + World VSM + Lumen GI | `12.86 ms` | `78 fps` |
| `lookdev-cloth-library` | OpenPBR 8 类物理织物 LookDev 展台 | `15.29 ms` | `65 fps` |
| `groom-realtime-strands-lumen-dlss` | **旗舰合体**：Lumen 双向 GI + SkinSSS + 16.8M PPLL + DLSS-DLAA | `16.34 ms` | `61 fps` |
| `groom-pathtracing-lss-dlss-rr` | 动态硬件 LSS BLAS Refit + 6-Bounce 光追 + DLSS-RR | `44.71 ms` | `22 fps` |

---

## 系统架构与特性一览

| 领域 | 核心能力 |
| :--- | :--- |
| **编辑器与交互工具** | SDL3 + Dear ImGui（docking）+ ImNodes；内置 Viewport、Scene Browser、Inspector、Material Graph、RenderGraph 独立编辑器、**Character Rig 控制面板**、Profiler、NVML Monitor、Console 与 `metallicctl` 远程调试协议 |
| **RenderGraph 与着色器** | `.metallic_graph.json` 声明式图资产、Pass 反射、活动子图裁剪、拓扑排序、自动同步屏障、Bindless Descriptor Heap 资源绑定；SPIR-V 1.6（Vulkan 1.4 目标环境）、**ShaderCacheV3** 磁盘+内存级联缓存与 Slang 后台热重载 |
| **RHI 与 Vulkan 1.4 后端** | RAII 设备与资源抽象；Volk、VMA（64 位 `VkBufferUsageFlags2` / Maintenance5）、Dynamic Rendering、Synchronization2、Buffer Device Address、`VK_EXT_descriptor_heap`、`VK_EXT_shader_object`、`VK_KHR_device_address_commands`、`VK_KHR_unified_image_layouts`、`VK_EXT_device_generated_commands`、Timeline Semaphore、独立异步计算/传输队列与版本化 Pipeline Cache |
| **GPU-Driven 与资产流送** | glTF/GLB 与 OpenUSD 导入；离线 Meshlet / LOD / Cluster 烘焙（`MeshletStreamAsset`）与运行时异步分页驻留；两阶段 HZB 剔除、Visibility Buffer、材质分箱、Mesh Shader 绘制、动态 CLAS/PTLAS/BLAS 与递归细分 |
| **实时 GI、阴影与大气** | 物理光照单位（lux/cd）、Cluster Light Grid、自动曝光与 ACES2 色调映射；Lumen 风格 GI（Mesh Cards Surface Cache / Mesh & Global Distance Fields / Radiance Cache / ScreenTrace / ShortRangeAO）、Virtual Shadow Maps（VSM）、物理大气、体积雾与动态体积云 |
| **毛发、毛皮与次表面散射** | `GroomSubsystem`（`.mgrm` v2）、Task+Mesh+PPLL 零拷贝发丝、DOM 自阴影 + Zinke Dual-Scattering、XPBD 发丝模拟与 7 原语头肩防穿模、动态硬件 LSS 光追；**Separable Burley SkinSSS**（发际线渗色 / 背光透射 / 湿角膜）；Deferred Stochastic & Alpha-Blend **Shell-Fur** |
| **角色驱动与实时物理** | `CharacterRigSubsystem`：GPU DQS/LBS 驻留流式页原地回写 + 增量 CLAS 更新 + 逐顶点运动矢量；单 Pass 稀疏位置/有限差分法线形变（`.mcmorph.bin`）；解析 2-Bone Leg IK、高跟双模式、自然待机微动与 `CatwalkWalk` 循环；定制 SMP 布料/藤蔓 XPBD + 13 组形态耦合碰撞体与 CBBE 3BA 软体阻尼弹簧 |
| **路径追踪、降噪与超分** | OpenPBR 统一材质闭合、SHaRC 辐射缓存、RTXDI / ReSTIR DI、NRD 去噪；NVIDIA Streamline **DLSS-SR / DLAA / DLSS-RR / DLSS-NR** 与 Reflex 低延迟 |
| **性能分析与诊断** | Tracy CPU/GPU 时序、Nsight NVTX 标记、一键 Nsight Graphics Capture + Replay GPU Trace、Nsight Aftermath 崩溃转储 |

---

## 环境要求

- **操作系统与编译器**：Windows x64 + Visual Studio MSVC（建议在 x64 Developer PowerShell 中执行构建）
- **GPU 与图形 API**：支持 **Vulkan 1.4** 及 `VK_EXT_shader_object`、`VK_KHR_device_address_commands`、`VK_EXT_descriptor_heap` 的显卡与驱动（硬件光追 / CLAS / LSS / DLSS 特性需 NVIDIA RTX 系列 GPU）
- **构建工具**：CMake ≥ 3.27、Ninja、Git（含 submodule）
- **Shader 编译器**：Slang（默认位于 `External/slang`，或通过 `-DSLANG_ROOT=<path>` 指定）

---

## 快速开始

### 1. 获取源码与子模块

```powershell
git clone --recurse-submodules <repo-url>
cd Metallic
# 若已克隆但尚未初始化子模块：
git submodule update --init --recursive
```

### 2. 配置与构建

使用仓库自带的 CMake Presets（默认支持 Ninja + `/Z7` 调试信息 + 可选 `sccache`）：

```powershell
# 日常开发配置（glTF + DLSS + SHaRC）
cmake --preset metallic-dev
cmake --build --preset metallic-dev

# 带调试符号的优化构建（推荐用于体验 Showcase 与 Nsight Graphics Capture）
cmake --preset metallic-relwithdebinfo
cmake --build --preset metallic-relwithdebinfo
```

包含 OpenUSD、NRD 与完整测试目标的构建（首次需先编译预编译依赖包）：

```powershell
cmake --preset metallic-deps-debug
cmake --build --preset metallic-deps-debug
cmake --preset metallic-full
cmake --build --preset metallic-full
```

### 3. 运行编辑器与内置 Showcase

推荐直接使用封装脚本 `./scripts/RunMetallic.ps1`（自动激活 x64 MSVC 环境并增量编译指定目标）：

```powershell
# 启动主编辑器（默认加载 Sponza 实时 GI / 物理大气）
.\scripts\RunMetallic.ps1 -Target Metallic -Preset metallic-relwithdebinfo

# 启动旗舰肖像毛发 + SkinSSS + Lumen GI + DLSS-DLAA 展台
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-realtime-strands-lumen-dlss')

# 启动 6 类 Chiang 物理发质库
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-hair-library')

# 橘猫与博古架 · 高阶短毛材质展台（首次拉取模型和毛束）
python Tools/FetchOrangeTabby.py
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-orange-tabby')

# 启动 Sponza 实时 GI vs 路径追踪对比展台
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'sponza-gi-compare')

# 启动 ABeautifulGame OpenPBR 路径追踪 + DLSS-RR
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'pathtracing-sample-dlss-rr')

# 启动 Shell-Fur World VSM + Lumen GI 展台
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'shell-fur-vsm-lumen-lookdev')

# 启动 4x4 km Ancient Rift Valley PCG 峡谷与动态云影（可在 Runtime Settings -> CloudView 调节风速风向）
.\scripts\RunMetallic.ps1 -Target MetallicPCGWorld -Preset metallic-relwithdebinfo -ExecutablePath 'Source/LookDev.exe' -ProgramArguments @('--sample', 'gpu-driven-ancient-rift-valley-4x4-daylight')
```

[橘猫展台说明](Asset/Characters/OrangeTabby/README.md) 包含博古架五机位、素色棚景和毛发对比用例。[GitHub Release](https://github.com/af8a2a/metallic/releases/tag/orange-tabby-v2) 提供运行包和可编辑的 Blender 工程。

无界面离线复现 1080p Showcase 截图或查询全部内置样例：

```powershell
# 查看全部内置 Sample ID
.\build-relwithdebinfo\Source\LookDev.exe --list-samples

# 无边框 1920x1080 离线渲染任意内置样例为 PPM
.\build-relwithdebinfo\Source\LookDev.exe --sample sponza-gi-realtime --frames 48 --capture out.ppm

# 运行 Groom 旗舰实时 vs 硬件 LSS 路径追踪基准对比
.\build-relwithdebinfo\Source\MetallicGroomSample.exe --compare-flagship Captures\GroomFlagship
```

#### LookDev 拖放与保存

- 可直接拖入 glTF、GLB、`.metallic_scene.json`、`.metallic_graph.json` 或 HDR/EXR 环境贴图。路径支持中文和表情符号。保存提示打开时，请先处理弹窗，再拖入下一个文件。
- 先点击要编辑的窗口。`Ctrl+S` 保存该文档，`Ctrl+Z` 撤销，`Ctrl+Y` 或 `Ctrl+Shift+Z` 重做。场景、材质图、SDK 文本和渲染图各自保留历史。`File` 和 `Edit` 菜单会标出当前目标。普通输入框保留文本撤销。
- `Apply to selected materials` 记入场景历史。要撤销整批应用，使用 `Edit → Undo Scene Edit` 或点回视口再按 `Ctrl+Z`。开启 `Watch character assets` 后，保存自己的修改不会触发重载。编译和预览不会清除文档的未保存标记。
- 视口工具栏里的渲染分辨率保存在渲染图中。即使修改时图窗口处于关闭状态，也可以重新打开渲染图窗口按 `Ctrl+Z` 撤销。相机位置保持不变。
- `Ctrl+Shift+S` 保存全部已修改的文档。换源、关窗或退出前可逐项保存、保留草稿、放弃或取消。标为 `stays open` 的文档不会被放弃。中途取消另存时，已成功保存的文件保留，其余修改留在编辑器里。
- 停止编辑约 2 秒后，编辑器会把自动草稿写入 `.metallic-local/drafts/`。正常保存或撤销回保存点会清除本次自动草稿。`Keep Drafts` 会先写入最新修改再继续。重启后用 `File → Recover Drafts...` 逐份恢复，副本保存在 `.metallic-local/recovered/`，重名会加编号。恢复列表按时间倒序排列，确认副本后可手动删除旧草稿。
- 遇到 `Scene Changed on Disk` 时，`Save Copy` 将修改写入新文件，原窗口仍保留未保存状态。`Cancel` 可继续编辑。确认取舍后，可用 `Replace Disk Version` 覆盖提示中的磁盘版本，或用 `Discard Local and Reload` 放弃本地修改并读取磁盘内容。
- `File → Save Render Graph` 保存内置模板时会提示另存副本，建议路径位于 `.metallic-local/graphs/`。在 `Deferred Only` 或 `Path Trace Only` 下仅导出当前分支，原对比图保持打开。要保存完整图，请先切回 `Comparison`。仅运行时生效的覆盖项不会写入图文件。
- `Save Preset` 支持中文名称。要更新已有预设，请先在列表里点 `Load`。如果磁盘版本已变化，可换名保存，或先重新加载。
- `Capture Clean HD PNG` 连续截图重名时会自动追加 `-2`、`-3` 等序号。脚本显式指定的输出路径保持不变。

#### 离线录制 MP4 或 GIF

`LookDev --record` 在同一次运行中连续渲染样例的预览输出，保留帧间历史，不采集桌面、编辑器 UI 或音频。需要包含 `libx264`（MP4）或 `palettegen`、`paletteuse`（GIF）的 FFmpeg。默认从 PATH 查找，也可追加 `--ffmpeg <可执行文件路径>`。已安装 `imageio-ffmpeg` 时可用 `python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())"` 查询路径。

```powershell
$lookdev = '.\build-relwithdebinfo\Source\LookDev.exe'
$shot = @('--sample', 'lookdev-substance-library', '--render-path', 'deferred',
          '--camera', '-4,4.3,14.2,0,3.4,0,35', '--orbit-degrees', '31.46')
& $lookdev @shot --record .cache\materials.mp4 --width 1280 --height 720 --warmup 32 --fps 30 --frames 90
& $lookdev @shot --record .cache\materials.gif --width 640 --height 360 --warmup 32 --fps 20 --frames 60
```

- `--record` 与 `--capture` 互斥。录制默认先预热 32 帧，随后输出 3 秒。`--frames` 只计入成片，截图模式仍计入全部渲染帧。`--warmup 0` 可记录启动过程。
- MP4 默认 30 fps，宽高必须为偶数。无限循环 GIF 默认 20 fps，帧延迟以 10 毫秒为单位取整。推荐用 10、20 或 25 fps。
- 默认保持相机不动。`--orbit-degrees` 围绕 `--camera` 的目标点沿世界 Y 轴旋转，正负值控制方向，360 度时不会重复首帧。镜头、环境时间和自动曝光按帧率推进，其他模拟沿用各自的时钟。离线回读和编码耗时不适合作为实时帧率依据。
- 指定新文件名，目录会自动创建。成功时退出码为 0，日志中有一行 `event` 为 `LookDevRecord` 的 JSON，含路径、样例、相机、尺寸、帧数与帧率。失败返回非零，已有成品不会被覆盖。

运行 `python tests/editor/RunLookDevRecordSmoke.py --executable $lookdev --ffmpeg <路径>` 可回归截图并解码检查两种录制格式。

#### AI Agent 调试与验收

在录制命令后追加 `--debug-bundle <新目录>` 可保存逐帧证据。也可用 JSON 用例在指定帧调整参数、触发前后帧留存、抓取纹理与缓冲区，或跟踪指定像素的 OpenPBR 样本。

```powershell
python -m pip install -r Tools/AgentDebug/requirements.txt
python Tools/MetallicAgent.py run Tools/AgentDebug/Examples/Calibration.json --executable $lookdev --output .cache/calibration
python Tools/MetallicAgent.py report .cache/calibration --output .cache/calibration-view
```

打开 `.cache/calibration-view/index.html` 检查画面与时间线。重放、定位首个差异、时序分析、独立性能实验、编辑器单步和只读 MCP 接入见[调试指南](Documentation/AgentDebug.md)。

编辑器内也可通过顶部菜单 **Built-in Sample** 随时切换全部样例，或直接将 `.gltf` / `.glb` / `.usd` 场景与 `.metallic_graph.json` 管线资产拖入视口加载。

### 4. 运行测试

CPU、场景、任务系统与工具链基础回归验证（无需可选闭源 SDK）：

```powershell
cmake --preset metallic-ci
cmake --build --preset metallic-ci
ctest --preset metallic-ci
```

---

## 许可证

Metallic 本体基于 [MIT License](LICENSE) 发布。`External/` 下的第三方依赖以及 `Shaders/Licenses/`、`Asset/` 中随附的着色器与模型资产受各自原始许可证约束，再分发或商用前请查阅对应目录下的版权与许可声明。`Documentation/Showcase/char_m2*.jpg` 仅用于展示引擎角色驱动与物理管线的实机渲染效果，所涉外部角色及服装资产不随本仓库分发。
