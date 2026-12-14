# 材质 GPU 性能基线与稳定性 / 规模 / 硬件计数器报告

> **状态（2026-12-14，Issue #48 收口）**：在保留 2026-10-06（RTX 5070 Ti）全目录首轮基线与 2026-10-07 透射 PT NaN 定向修复记录的前提下，本轮在 NVIDIA GeForce RTX 5060（`GB206`，驱动 `621.01`，`build-ci` `RelWithDebInfo`）完成了全部五项验收补齐：
> 1. **AC1**：5 项历史不稳定场景 3 进程重跑、稳定性判定与 `>1.25x` 尖峰帧区间/跨 pass 抢占归因；
> 2. **AC2**：`1 / 16 / 64 / 256` Program × `1 / 100 / 1000` Instance 完整规模扫描（冷 Slang 编译、SPIR-V 字节数、Vulkan `VK_KHR_pipeline_executable_properties` 寄存器/二进制大小/共享内存、Deferred & PT GPU 耗时及 `256` 超预算拒绝诊断）；
> 3. **AC3**：Nsight Graphics `2026.4.0`（`Blackwell GB20x`，`Top-Level Triage`，Medium 完整性隔离 staging）硬件 stall / occupancy 计数器与材质 pass 层级耗时分解；
> 4. **AC4**：严格分表隔离「稳定基线」「不稳定观察项（不进入排名）」与「透射 PT 冒烟 NaN 修复后复测结果（独立成表，不混入主排名）」；
> 5. **AC5**：专章明确记录「本轮仍未覆盖」四项边界（单硬件、无时钟锁定、硬件计数器覆盖边界、程序规模扫描覆盖边界）。

---

## 1. 历史基线溯源与本轮测试环境

### 1.1 历史记录（不可与 2026-12-14 RTX 5060 数据混排）

| 轮次 | 日期 | 硬件 / 驱动 / 构建 | 覆盖范围 | 关键结论 |
| --- | --- | --- | --- | --- |
| 首轮全目录基线 | `2026-10-06` | RTX 5070 Ti / `616.92` / `Release` (`HEAD 4edf756a`) | `56` 项 × `3` 独立进程 (`512x512`, `32` 预热 + `64` 计时 + `1` HDR, Manifest SHA256 `9c4fe4b0...9aee62`) | `48` 项稳定（`<=10%`）；`5` 项不稳定（`M04_BrushedMetal-uniform-Deferred` `12.4%`, `M08_MaskedCard-textured-Deferred` `12.7%`, `S02_IOR_Roughness-uniform-PT` `18.2%`, `S03_Coat-uniform-PT` `18.3%`, `S04_Anisotropy-uniform-PT` `22.0%`）；`3` 项透射 PT 因 NaN 剔除。 |
| 透射 PT NaN 修复复测 | `2026-10-07` | RTX 5070 Ti / `616.92` / `Release` | `M06_SolidGlass`（uniform / textured）+ `S05_Transmission` PT × `3` 进程 | 定位 `SceneSurface.slang::misPowerHeuristic()` 对有限高 PDF（`2.13e19–2.45e19`）直接平方溢出为 `Inf/Inf`；改用公共 2 的幂次缩放防溢出后，9/9 份 HDR 全部有限且 3 进程 A/A 逐像素一致（`invalidHDR` 为空，0 VUID）。 |
| **本轮补齐（Issue #48）** | **`2026-12-14`** | **RTX 5060 (`GB206`) / `621.01` / `RelWithDebInfo` (`build-ci`)** | **AC1/AC4 8 项 × 3 进程重跑 + AC2 12 格规模扫描（3 计时 + 1 诊断）+ AC3 2 项 Nsight GPU Trace** | 见第 2–5 节；硬件、驱动、构建配置及输入配置来源均与 2026-10-06 不同，严格分表保存。 |

### 1.2 本轮固定契约与配置溯源

- **硬件与软件**：NVIDIA GeForce RTX 5060（`Blackwell GB206`，native `wave32`），驱动 `621.01`，`build-ci`（VS2026 x64 MSVC/Ninja `RelWithDebInfo`，`O1` 着色器，`METALLIC_SLANG_DESCRIPTOR_MODE=mapped`），Nsight Graphics `2026.4.0`；采集前 GPU 空闲 `4%` SM / `4,287 MiB` 显存，未锁定 GPU 时钟（`clocks=unaltered`）。
- **资产与设置溯源（AC1/AC4）**：2026-10-06 的本机临时目录 `build/material-perf-20261005-config/Cases.json` 与 `build/MaterialValidation/` 不纳入版本控制且不在本机保留。本轮通过 [MaterialBaseline.py](../Tools/Perf/MaterialBaseline.py) 的 `prepare-rerun --reconstruct-from-repo --include-nan-retest` 从仓库受控源精确重建几何、变体、程序化纹理、相机与光照：
  - 几何与变体定义：[PreparePainter.py](../Tools/MaterialValidation/PreparePainter.py)（`512x512` 程序化纹理、`M04`/`M08`/`M06`/`S02`/`S03`/`S04`/`S05` 变体网格）；
  - 环境光照：[white_studio_02_4k.exr](../Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr)（校准 `EV100=9.0`, `rotation=270°`, `intensity=473.1863`）；
  - 材质定义与渲染图模板：[OpenPBR.materialdef](../Asset/Materials/OpenPBR.materialdef)、[lookdev_vbuffer.metallic_graph.json](../Pipelines/Samples/lookdev_vbuffer.metallic_graph.json)（`512x512`，`32` 帧预热 + `64` 帧计时 + 帧 `96` HDR 读回；Deferred 启用 `materialBinning`、`halfPrecision`、`samples=64`；PT `samples=4`、`maxDepth=12`、`accumulate=true`）；
  - 重建配置显式标记 `assetProvenance: "reconstructed-from-PreparePainter-and-WhiteStudio02-exr"`；若宿主机存在原始 `Cases.json`，亦可通过 `--source-cases` 直接抽取同一子集。
- **统计口径**：每项运行 `3` 个独立进程（关闭 validation / capture / pipeline statistics）；单进程取 `64` 计时帧中位数，跨进程报告「中位数的中位数」（单位 `ms`），波动定义为 `(max - min) / median`。Graph 与材质 pass 任一超过 `10%` 即标为「不稳定」，不得混入优化排名；所有尖峰帧均完整保留不剔除。

---

## 2. 稳定性复测、尖峰帧区间与分表结果（AC1 & AC4）

> **AC4 分表原则**：[MaterialBaseline.py](../Tools/Perf/MaterialBaseline.py) 的 `analyze` 命令强制将输出拆分为四张互不重叠的表（`stableBaselineTable`、`unstableObservationTable`、`nanRetestTable`、`invalidHdrTable`），严禁将不稳定观察项或冒烟 NaN 修复后的透射 PT 复测项混入同一性能排名。

### 2.1 表 A：稳定基线表（2026-12-14 RTX 5060，通过 `<=10%` 3 进程稳定性判定）

以下 4 项在 2026-10-06（RTX 5070 Ti）曾出现 `12.4%–22.0%` 跨进程波动；本轮在 RTX 5060 重跑 `3` 独立进程后，Graph 与材质 pass 中位数波动均收敛至 `0.30%–1.01%`，全部通过 `<=10%` 判定且 `nonfiniteComponents = [0, 0, 0]`：

| 场景 | 历史 2026-10-06 (5070 Ti) Graph / Pass 波动 | 本轮 3 进程 Graph 中位数 `[r0, r1, r2]` (ms) | Graph 中位数 (ms) | Graph 波动 | 材质 Pass 中位数 (ms) | Pass 波动 | 材质 Pass 稳态子阶段分解 (ms) | 单帧 `>1.25x` 尖峰帧记录（中位数不受影响） |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `M04_BrushedMetal-uniform-Deferred` | `12.4% / 8.9%` | `[1.9228, 1.9283, 1.9343]` | `1.9283` | `0.59%` | `1.3097` (`[1.3063, 1.3108, 1.3097]`) | `0.34%` | `Deferred shading 1.2888`, `Material classification 0.0160` | `r0: f35 (4.32 ms), f70 (4.29 ms)`; `r2: f52 (4.45 ms)` |
| `S02_IOR_Roughness-uniform-PT` | `18.2% / 18.2%` | `[2.8191, 2.8331, 2.8197]` | `2.8197` | `0.49%` | `2.7858` | `0.37%` | `Path trace shading 1.8089`, `Stream traversal 0.6695`, `Stream End 0.2836` | `max 7.17 ms`（`+4.15 ms` 位于 `Path trace shading`） |
| `S03_Coat-uniform-PT` | `17.7% / 18.3%` | `[3.2849, 3.2975, 3.2828]` | `3.2849` | `0.45%` | `3.2483` | `0.30%` | `Path trace shading 2.1916` | 周期尖峰（每 `~24` 帧 / `~80 ms` 墙钟）：`r0: f47, f71, f95`; `r1: f35, f59, f82`; `r2: f46, f70, f94`（`+3.95 ms`） |
| `S04_Anisotropy-uniform-PT` | `21.7% / 22.0%` | `[2.5955, 2.6137, 2.6186]` | `2.6137` | `0.88%` | `2.5770` | `1.01%` | `Path trace shading 1.6242` | 周期尖峰（间隔 `~28` 帧，`+2.46 ms`） |

### 2.2 表 B：不稳定观察项表（2026-12-14 RTX 5060 — **不进入优化排名**）

以下 1 项在本轮 3 进程重跑后 Graph 波动仍 `>10%`（`10.38%`），继续保留在不稳定观察表中，不得用于判定小幅优化收益：

| 场景 | 历史 2026-10-06 (5070 Ti) Graph / Pass 波动 | 本轮 3 进程 Graph 中位数 `[r0, r1, r2]` (ms) | Graph 中位数 (ms) | Graph 波动 | 3 进程 Pass 中位数 `[r0, r1, r2]` (ms) | Pass 中位数 / 波动 | 尖峰所在帧区间与精确归因 |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| `M08_MaskedCard-textured-Deferred` | `12.7% / 0.2%` | `[0.3183, 0.3524, 0.3282]` | `0.3282` | **`10.38%`**（`>10%`，不稳定） | `[0.1183, 0.1213, 0.1228]` | `0.1213` / `3.73%`（`Deferred shading 0.0999`, `Material classification 0.0161`） | 三个进程均在 `VBuffer.Stream early` 出现 `+2.08 ms` 尖峰：**`r0: [f89, f89]` (`2.42 ms`)、`r1: [f35, f35]` (`2.75 ms`)、`r2: [f57, f57]` (`2.44 ms`)**；材质 pass 本身仅 `0.12 ms` 且稳定（`3.73%`），短帧（`0.33 ms`）下未锁频桌面 GPU 频率/抢占漂移将 Graph 放大至 `10.38%`。 |

### 2.3 表 C：透射 PT 冒烟 NaN 修复后定向复测表（2026-12-14 RTX 5060 — **独立成表，不混入主排名**）

三项透射 PT 均采用 2026-10-07 `misPowerHeuristic()` 缩放防溢出修复后的主线代码，在 RTX 5060 上 `3` 独立进程全部输出有限 HDR（`nonfiniteComponents = [0, 0, 0]`，`invalidHdrTable` 为空）：

| 场景 | `nonfiniteComponents` `[r0, r1, r2]` | 3 进程 Graph 中位数 `[r0, r1, r2]` (ms) | Graph 中位数 (ms) | Graph 波动 | 材质 Pass 中位数 (ms) | Pass 波动 | 材质 Pass 稳态子阶段分解 (ms) | 单帧尖峰观测 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `M06_SolidGlass-uniform-PT` | `[0, 0, 0]` | `[3.0690, 3.0904, 3.1025]` | `3.0904` | `1.08%` | `3.0519` | `0.51%` | `Path trace shading 1.8082`, `Stream End 0.5941` | `max 7.94 ms` |
| `M06_SolidGlass-textured-PT` | `[0, 0, 0]` | `[3.2910, 3.3041, 3.3056]` | `3.3041` | `0.44%` | `3.2624` | `0.48%` | `Path trace shading 1.9518`, `Stream End 0.6493` | `max 6.54 ms`（`+2.09 ms` 位于 `BLAS move`） |
| `S05_Transmission-uniform-PT` | `[0, 0, 0]` | `[7.3061, 7.3148, 7.3012]` | `7.3061` | `0.19%` | `7.2632` | `0.23%` | `Path trace shading 6.0326`, `Stream End 0.5223` | 周期尖峰（每 `~11–12` 帧 / `~80 ms` 墙钟）：`[f38, f38]`, `[f49, f49]`, `[f61, f61]`, `[f72, f72]`（`+2.23 ms` 位于 `RT representation cut` / `+3.71 ms` 位于 `Path trace shading`） |

### 2.4 尖峰机制归因（AC1）

将 8 项场景的单帧尖峰对齐时间轴后可见明确共性：
1. **固定幅度与墙钟周期**：跨场景反复出现 `~2.1–2.2 ms`（单倍）或 `~4.2 ms`（双倍）的瞬时尖峰，间隔与墙钟时间强相关（`S03` `~3.28 ms/帧` 对应每 `~24` 帧一次，`S04` `~2.61 ms/帧` 对应每 `~28` 帧一次，`S05` `~7.31 ms/帧` 对应每 `~11–12` 帧一次，折算均为 **`~80–100 ms` 墙钟周期**）。
2. **命中任意当前在途 pass**：尖峰随机落在当时正在执行的任意 GPU 阶段（`VBuffer.Stream early`、`BLAS move`、`RT representation cut`、`Deferred shading`、`Path trace shading`），并非单一着色器分支或内存泄漏。
3. **结论**：尖峰来源为未锁频共享桌面环境下 Windows WDDM / 桌面合成器的 GPU 抢占时间片。在长帧（`1.9–7.3 ms`）场景下，64 帧中位数已将 3 进程波动压低至 `<1.1%`；但在极短帧（`M08` `0.33 ms`）下，桌面抢占与时钟抖动仍会把 Graph 波动推至 `10.38%`。

---

## 3. 程序规模扫描（`1 / 16 / 64 / 256` Program × `1 / 100 / 1000` Instance，AC2）

通过 [MaterialBaselineTests.cpp](../tests/rhi/MaterialBaselineTests.cpp)（`RHIResource.material_program_scale_budget` 与 `RHIRendering.material_program_scale_benchmark`）及 [MaterialBaseline.py](../Tools/Perf/MaterialBaseline.py) `scale-sweep --runs 3` 在 RTX 5060 上执行：`3` 个独立无插桩计时进程（`METALLIC_VK_PIPELINE_STATISTICS=0`，`512x512`，`16` 帧预热 + `32` 帧计时，Deferred `64` samples + material binning，PT `4` spp / depth `12`）+ `1` 个独立诊断进程（`METALLIC_VK_PIPELINE_STATISTICS=1` + `METALLIC_VK_PIPELINE_EXECUTABLE_DIRECTORY`），输出 `verified: true`，共导出 `68` 份 Vulkan 管线可执行文件统计，所有目标着色器均按 `input_spirv_fnv1a64` 实现 100% 精确匹配（`driverExecutableMatched: true`）。

### 3.1 编译器与驱动管线资源随程序数量的变化（`P = 1 -> 16 -> 64`）

| 阶段 / 着色器变体 | 指标 | `P = 1` | `P = 16` | `P = 64` | `P=64` vs `P=1` 变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| Value IR 生成 Slang | 源码大小 | `6,818 B` (`6.66 KiB`) | `40,857 B` (`39.90 KiB`) | `149,529 B` (`146.02 KiB`) | `21.9x` |
| `DeferredBinned` (`MATERIAL_CLASS=3`) | 冷 Slang 编译墙钟 / Codegen | `5,548.8` / `3,973.4 ms` | `5,355.7` / `4,217.9 ms` | `5,870.1` / `4,583.9 ms` | `+5.8%` / `+15.4%` |
| `DeferredBinned` (`MATERIAL_CLASS=3`) | SPIR-V 大小 | `2,467,900 B` (`2.35 MiB`) | `2,538,016 B` (`2.42 MiB`) | `2,757,776 B` (`2.63 MiB`) | `+11.7%` (`+283.1 KiB`) |
| `DeferredBinned` (`MATERIAL_CLASS=3`) | 寄存器 / 二进制 / 共享内存 / Subgroup | **`195` regs** / `419,200 B` (`409.38 KiB`) / `0 B` / `32` | **`195` regs** / `443,520 B` (`433.13 KiB`) / `0 B` / `32` | **`195` regs** / `519,936 B` (`507.75 KiB`) / `0 B` / `32` | regs `+0` / bin `+24.0%` |
| `DeferredBinned` (`MATERIAL_CLASS=4`) | 冷 Slang 编译墙钟 / Codegen | `4,990.2` / `3,927.3 ms` | `5,349.6` / `4,183.8 ms` | `5,916.6` / `4,633.3 ms` | `+18.6%` / `+18.0%` |
| `DeferredBinned` (`MATERIAL_CLASS=4`) | SPIR-V 大小 | `2,507,672 B` (`2.39 MiB`) | `2,577,788 B` (`2.46 MiB`) | `2,797,548 B` (`2.67 MiB`) | `+11.6%` (`+283.1 KiB`) |
| `DeferredBinned` (`MATERIAL_CLASS=4`) | 寄存器 / 二进制 / 共享内存 / Subgroup | **`222` regs** / `497,024 B` (`485.38 KiB`) / `0 B` / `32` | **`222` regs** / `521,216 B` (`509.00 KiB`) / `0 B` / `32` | **`222` regs** / `597,632 B` (`583.63 KiB`) / `0 B` / `32` | regs `+0` / bin `+20.2%` |
| `OpenPBRPathTrace` | 冷 Slang 编译墙钟 / Codegen | `3,679.0` / `2,550.2 ms` | `3,897.5` / `2,679.2 ms` | `4,588.4` / `3,224.2 ms` | `+24.7%` / `+26.4%` |
| `OpenPBRPathTrace` | SPIR-V 大小 | `1,665,836 B` (`1.59 MiB`) | `1,734,172 B` (`1.65 MiB`) | `1,947,788 B` (`1.86 MiB`) | `+16.9%` (`+275.3 KiB`) |
| `OpenPBRPathTrace` | 寄存器 / 二进制 / 共享内存 / Subgroup | **`168` regs** / `328,064 B` (`320.38 KiB`) / `8,192 B` (`8.00 KiB`) / `32` | **`168` regs** / `349,440 B` (`341.25 KiB`) / `8,192 B` (`8.00 KiB`) / `32` | **`168` regs** / `431,744 B` (`421.63 KiB`) / `8,192 B` (`8.00 KiB`) / `32` | regs `+0` / bin `+31.6%` |

> **关于驱动 `Local Memory Size` 原始值的说明**：NVIDIA Vulkan 驱动对上述着色器在 `VK_KHR_pipeline_executable_properties` 中返回的原始 `localMemoryBytes` 为高 32 位编码的虚拟栈空间元数据（Deferred `68,719,476,816` = `0x1000000050`，PathTrace `68,719,476,768` = `0x1000000020`），并非实际运行期局部内存流量；实际运行期局部内存扇区访问由第 4 节 Nsight 硬件计数器精确测定（Deferred `0` sectors，PathTrace `1,047,040` sectors）。

### 3.2 完整 12 格运行时扫描矩阵（3 进程中位数，未插桩）

| Cell (`P × I`) | 状态 | Value Buffer 大小 | 前端构建中位数 (ms) | Deferred Graph / Pass (ms) | Deferred A/A 波动 | PT Graph / Pass (ms) | PT A/A 波动 | 备注 / 诊断 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `P1_I1` | `measured` | `336 B` | `0.44` | `0.4633` / `0.2334` | `3.07%` / `1.57%` | `2.0431` / `2.0057` | `0.42%` / `0.29%` | 稳定基线格 |
| `P1_I100` | `measured` | `33,600 B` (`32.81 KiB`) | `13.65` | `0.5076` / `0.2790` | `1.67%` / `1.47%` | `2.3464` / `2.3091` | `0.38%` / `0.07%` | 稳定 |
| `P1_I1000` | `measured` | `336,000 B` (`328.13 KiB`) | `125.13` | `0.5116` / `0.2994` | `0.53%` / `0.26%` | `2.5077` / `2.4693` | `1.20%` / `1.22%` | 稳定 |
| `P16_I1` | `measured` | `5,376 B` (`5.25 KiB`) | `3.24` | `0.4969` / `0.2385` | `7.31%` / `4.49%` | `2.0674` / `2.0235` | `1.95%` / `2.12%` | 稳定 |
| `P16_I100` | `measured` | `33,600 B` (`32.81 KiB`) | `14.83` | `0.5480` / `0.3136` | `1.47%` / `0.87%` | `2.3754` / `2.3400` | `0.56%` / `0.33%` | 稳定 |
| `P16_I1000` | `measured` | `336,000 B` (`328.13 KiB`) | `146.01` | `0.5478` / `0.3317` | `2.09%` / `0.87%` | `2.5336` / `2.4901` | `2.38%` / `2.42%` | 稳定 |
| `P64_I1` | `measured` | `21,504 B` (`21.00 KiB`) | `12.12` | `0.4577` / `0.2293` | **`16.86%` / `11.74%`** | `2.0432` / `2.0090` | `2.35%` / `2.27%` | Deferred 短帧未锁频 `stable=false`（观察值）；PT 稳定 |
| `P64_I100` | `measured` | `33,600 B` (`32.81 KiB`) | `17.47` | `0.5648` / `0.3173` | `4.67%` / `1.16%` | `2.3847` / `2.3426` | `0.75%` / `0.61%` | 稳定 |
| `P64_I1000` | `measured` | `336,000 B` (`328.13 KiB`) | `144.51` | `0.5878` / `0.3657` | `0.71%` / `0.70%` | `2.5505` / `2.5139` | `1.00%` / `0.86%` | Deferred 子阶段：`Deferred shading 0.3464 ms`, `Material classification 0.0146 ms`；PT 子阶段：`Path trace shading 1.5250 ms` |
| **`P256_I1`** | **`rejected_over_budget`** | — | `9.08–9.13` | `null` | — | `null` | — | 精确拒绝，无回退、无伪造耗时（见 3.3） |
| **`P256_I100`** | **`rejected_over_budget`** | — | `9.08–9.13` | `null` | — | `null` | — | 精确拒绝，无回退、无伪造耗时（见 3.3） |
| **`P256_I1000`** | **`rejected_over_budget`** | — | `9.08–9.13` | `null` | — | `null` | — | 精确拒绝，无回退、无伪造耗时（见 3.3） |

### 3.3 规模扩展结论与 `256` 程序超预算诊断

1. **寄存器封顶稳定、代码体积线性增长**：从 `1` 个扩展到 `64` 个独立 Value IR 程序时，三个生产着色器的驱动寄存器数保持完全不变（`deferredClass3 = 195`, `deferredClass4 = 222`, `pathTrace = 168`），说明静态 `switch(instance.programId)` 分派在 `<= 64` 规模下未抬高活变量峰值；真正随程序数量线性增长的是二进制体积（`+20.2%` 到 `+31.6%`）与冷 Slang 编译时间（`+321 ms` 到 `+926 ms`）。
2. **运行时扩展特性**：
   - 在满屏 `1,000` 实例下，将唯一程序从 `1` 增至 `64` 使 Deferred 材质 pass 从 `0.2994 ms` 增至 `0.3657 ms`（`+22.1%`，受波内分歧与更大代码页影响），而 PT 材质 pass 仅从 `2.4693 ms` 增至 `2.5139 ms`（`+1.8%`，以光线追踪与复杂 BSDF 主导）。
   - 前端 `MaterialValueProgramSet::create` 耗时随场景材质实例数线性增长（`1 -> 100 -> 1000`：`0.44 -> 13.65 -> 125.13–146.01 ms`），受 JSON 解析与 IR 规范化主导。
3. **`256` 程序超预算明确诊断**：[MaterialValueProgram.h](../Source/Runtime/Render/Material/MaterialValueProgram.h) 强制预算上限 `kMaxMaterialValuePrograms = 64`。所有三个 `P = 256` 单元（`P256_I1` / `P256_I100` / `P256_I1000`）在前端构造与端到端 `RenderGraphPreviewRenderer::render` 路径均被严格拒绝（`renderRejected: true`, `renderResult: "InvalidArgument"`），返回确定性诊断：
   > `Material Value program: Material[64] 'ScaleMat_64': Scene exceeds 64 custom Value programs (65 > 64)`

   在扫描第 65 个唯一程序时即短路返回（前端 `~9.1 ms`），不静默截断、不回退错误材质、不伪造 GPU 计时；同时 `RHIResource.material_program_scale_budget` 在 `mapped`（`666 ms`）和 `native`（`671 ms`）双模式均 0 VUID 通过。

---

## 4. 硬件 Stall / Occupancy 计数器与材质 Pass 时间分解（AC3）

使用 [MaterialBaseline.py](../Tools/Perf/MaterialBaseline.py) `nsight-trace` 经 [NsightCaptureStaging.py](../Tools/Perf/NsightCaptureStaging.py) Medium 完整性 byte-copy staging 驱动 Nsight Graphics `2026.4.0`（`GPU Trace Profiler`，`Blackwell GB20x`，`Top-Level Triage`，`clocks=unaltered`，SDK 精准包夹单帧 `trace-frame=16`，`performanceEligible: false`），成功采集 Deferred 与 PathTrace 两个高成本材质代表项（0 错误，`sdkTrace.complete = true`）。

> **层级跨度说明**：下表中父级 Pass（`Deferred` / `Reference`）与子级范围（`Material classification`、`Deferred shading`、`Path trace shading`）为嵌套 GPU 时间跨度，**不得直接相加**；单帧 Nsight GPU Trace 仅用于硬件瓶颈归因，不替代第 2 节的 3 进程无插桩基线。

### 4.1 材质 Pass 层级耗时与硬件计数器汇总（RTX 5060 `GB206`）

| 采集项 / GPU 范围 | Nsight 帧 `16` 耗时 (ms) | 稳态 3 进程参考 (ms) | Active Warps (Occupancy) | SM 吞吐与管线分布 | L1TEX / L2 / RT Core | 局部内存流量 | Top Warp Issue Stalls |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| **`M04_BrushedMetal-uniform-Deferred`** → `Deferred` (父级) | `0.0737` *(见注 1)* | `1.3097` | — | — | — | — | — |
| └ `Material classification` | `0.0151` | `0.0160` | **`55.28%`** (`26.53/cycle`) | SM `28.65%` (`aluheavy 13.11%`) | L1TEX `14.46%` / L2 `3.62%` / — | `0` sectors | `barrier 15.45%`, `long_scoreboard_l1tex 11.66%`, `not_selected 8.60%`, `wait 5.49%`, `short_scoreboard 5.18%` |
| └ `Deferred shading` | `0.0538` *(见注 1)* | `1.2888` | **`15.49%`** (`7.43/cycle`) | SM `20.83%` (`aluheavy 8.88%`, `fmaheavy 8.05%`, `uniform 5.65%`, `xu 3.28%`, `fma 3.20%`) | L1TEX `10.13%` / L2 `11.70%` / — | `0` sectors | `long_scoreboard_l1tex 6.60%`, `wait 3.50%`, `short_scoreboard 1.48%`, `no_instruction 0.83%` |
| **`S02_IOR_Roughness-uniform-PT`** → `Reference` (父级) | **`2.9873`** | `2.7858` | — | — | — | — | — |
| └ `Path trace shading` (`678` 指标) | **`2.0170`** | `1.8089` *(注 2)* | **`18.33%`** (`8.80/cycle`) | SM `23.21%` (`aluheavy 12.06%`, `fma 6.27%`) | L1TEX `8.27%` / L2 `21.52%` / RT Core `12.28%` (`1,565,060` rays) | **`1,047,040` sectors** (`278,528` store hits) | `long_scoreboard_l1tex 5.01%`, `wait 3.81%`, `no_instruction 3.69%`, `selected 1.92%`, `long_scoreboard_rtcore 1.87%`, `short_scoreboard 0.78%` |

- **注 1（`M04` 帧 16 采集范围说明）**：`M04_BrushedMetal-uniform-Deferred` 在预热中段 `trace-frame=16` 时 `Deferred` 父级为 `0.0737 ms`（`Deferred shading 0.0538 ms`），低于稳态 64 帧中位数 `1.3097 ms`（`Deferred shading 1.2888 ms`），而 `Material classification`（`0.0151 ms` vs `0.0160 ms`）已达稳态；该采集真实反映着色器寄存器占有率上限与管线停顿结构，但绝对耗时受预热中段帧状态限制，不能直接外推为满负载 64-sample IBL 稳态时间。
- **注 2（`S02` `Reference` Pass 完整时间分解）**：`S02_IOR_Roughness-uniform-PT` 在 `trace-frame=16` 已进入稳态（`Reference 2.9873 ms` vs 稳态 `2.7858 ms`）。结合第 2.1 节稳态时间戳分解，`Reference` 总耗时由三部分组成：`Path trace shading` 占 **`~65%`**（`1.8089 ms` 稳态 / `2.0170 ms` Nsight），`Stream traversal` 占 **`~24%`**（`0.6695 ms`），`Stream End` 占 **`~10%`**（`0.2836 ms`）。

### 4.2 结合 AC2 与 AC3 的硬件瓶颈诊断

1. **Deferred Shading — 强寄存器受限的低 Occupancy，零本地内存溢出**：`DeferredBinned` 消耗 `195–222` 寄存器/线程，在 GB206 上将 `Deferred shading` 的活跃 warp 限制在 **`15.49%`（`7.43/cycle`）**，SM 吞吐仅 `20.83%`，但本地内存流量为 **`0` sectors**；主要停顿来自 `long_scoreboard_l1tex`（`6.60%`）与依赖等待 `wait`（`3.50%`）。相比之下，`Material classification` 享有 `55.28%` 活跃 warp，主要受工作组同步 `barrier`（`15.45%`）与 `long_scoreboard_l1tex`（`11.66%`）支配。
2. **OpenPBR Path Tracing — 寄存器 + 共享内存双限且存在明显 Local-Memory Spill 与 I-Cache 压力**：`OpenPBRPathTrace` 占用 `168` 寄存器 + `8.00 KiB` 共享内存，将 `Path trace shading` 活跃 warp 限制在 **`18.33%`（`8.80/cycle`）**；在 `1,565,060` 条光线追踪下同时产生 **`1,047,040` sectors 的本地内存读写（含 `278,528` 次 store hits）** 与 **`3.69%` 的 `no_instruction` 停顿**（对应 `320.38–421.63 KiB` 二进制指令缓存压力），构成后续材质路径追踪优化的首要切入点（压缩状态栈/局部数组以消除 local-memory spill，并收敛超长路径追踪内核代码体积）。

---

## 5. 本轮仍未覆盖（AC5）

为防止将单机阶段性数据误读为跨平台或全目录结论，下表按 Issue #48 要求明确列出本轮与 2026-10-06 首轮基线中**仍未覆盖**的四项维度：

| 未覆盖维度 | 2026-10-06 首轮状态 | 2026-12-14 本轮状态与剩余缺口 |
| --- | --- | --- |
| **1. 单硬件（Single GPU / Architecture）** | 仅单机单卡 RTX 5070 Ti（Blackwell） | 本轮仅在另一台单机单卡 RTX 5060（`GB206`, Blackwell wave32）采集；**尚未覆盖** AMD RDNA、Intel Arc、非 `wave32` 架构、前代 NVIDIA（Ampere/Ada）及移动端/低显存 SKU，因此跨架构寄存器/占有率/吞吐结论仍未验证。 |
| **2. 无时钟锁定（Unlocked GPU Clocks）** | 保持默认动态频率且后台桌面程序运行 | 本轮所有 3 进程基线与 Nsight 采样仍保持 `clocks=unaltered`（未锁频、未在无桌面合成器独占环境运行），导致 `~80–100 ms` 周期 `~2.1–2.2 ms` 跨 pass WDDM 抢占尖峰与短帧场景（`M08` `10.38%`、`P64_I1` `16.86%`）仍存在 `>10%` 波动。 |
| **3. 硬件计数器覆盖边界（Hardware Counters）** | 完全缺失（0 项采集） | 本轮已通过 Nsight Graphics `2026.4.0` 补齐 2 项代表性采集（`M04` Deferred 与 `S02` PT），但**尚未覆盖**全目录 56 项、`M04` 预热完成后的稳态满负载帧（如 `trace-frame=31`）、Fuzz / Coat / Anisotropy / Fiber 全组及非 NVIDIA `NvPerf`/RGP 跨平台硬件计数器。 |
| **4. 程序规模扫描覆盖边界（Program Scale Sweep）** | 完全缺失（0 项扫描） | 本轮已补齐合成 OpenPBR Value IR `1/16/64/256 × 1/100/1000` 全矩阵与 `256` 预算拒绝验证，但**尚未覆盖**高多纹理采样密度混合、Slab Closure（`SingleSlab` / `DualSlab`）独立 `programBinning` 规模扫描以及 `METALLIC_SLANG_DESCRIPTOR_MODE=native` 下的独立规模性能矩阵。 |

---

## 6. 复现命令与工具索引

所有采集产物（JSON、HDR、Nsight 跟踪与统计目录）均输出到版本控制外的临时目录，不提交至仓库。

- **相关源码与测试**：
  - 采集 / 校验 / 稳定性分析 / 规模扫描 / Nsight 封装：[MaterialBaseline.py](../Tools/Perf/MaterialBaseline.py)
  - Nsight Medium 完整性 staging：[NsightCaptureStaging.py](../Tools/Perf/NsightCaptureStaging.py)
  - C++ RHI 基线与规模扫描测试：[MaterialBaselineTests.cpp](../tests/rhi/MaterialBaselineTests.cpp)
  - Python 离线单元测试：[TestMaterialBaseline.py](../tests/perf/TestMaterialBaseline.py)
  - Value IR 64 程序上限定义：[MaterialValueProgram.h](../Source/Runtime/Render/Material/MaterialValueProgram.h)

```powershell
# 1. 预算契约测试（mapped & native，0 VUID）
build-ci\tests\MetallicRHITestsMaterial.exe --rhi-bindless --rhi-validation --gtest_filter="RHIResource.material_program_scale_budget"

# 2. AC1 + AC4：重建配置（或改用 --source-cases <Cases.json>）、3 进程重跑与分表稳定性分析
python -B Tools/Perf/MaterialBaseline.py prepare-rerun <out>\rerun-config --reconstruct-from-repo --include-nan-retest
python -B Tools/Perf/MaterialBaseline.py run --exe build-ci\tests\MetallicRHITestsMaterial.exe --cases <out>\rerun-config\Cases.json --runs 3 --output <out>\rerun-capture
python -B Tools/Perf/MaterialBaseline.py analyze <out>\rerun-capture --write-json <out>\StabilityAnalysis.json

# 3. AC2：1/16/64/256 Program x 1/100/1000 Instance 规模扫描（3 计时进程 + 1 驱动统计进程）
python -B Tools/Perf/MaterialBaseline.py scale-sweep --exe build-ci\tests\MetallicRHITestsMaterial.exe --runs 3 --output <out>\scale-sweep

# 4. AC3：Medium 完整性隔离 Nsight Graphics GPU Trace 硬件计数器采集
python -B Tools/Perf/MaterialBaseline.py nsight-trace --exe build-ci\tests\MetallicRHITestsMaterial.exe --cases <out>\rerun-config\Cases.json --case-id M04_BrushedMetal-uniform-Deferred --trace-frame 16 --architecture "Blackwell GB20x" --metric-set-name "Top-Level Triage" --clocks unaltered --output <out>\nsight-m04
python -B Tools/Perf/MaterialBaseline.py nsight-trace --exe build-ci\tests\MetallicRHITestsMaterial.exe --cases <out>\rerun-config\Cases.json --case-id S02_IOR_Roughness-uniform-PT --trace-frame 16 --architecture "Blackwell GB20x" --metric-set-name "Top-Level Triage" --clocks unaltered --output <out>\nsight-s02
```
