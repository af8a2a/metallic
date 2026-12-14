# Meshlet 位置编码与整页无损回读

[议题 #69](https://github.com/af8a2a/metallic/issues/69) 的位置实验来自
[8d8bbe4b](https://github.com/af8a2a/metallic/commit/8d8bbe4bb79e81e5ed19f06f125ba8af23246197)。
当前实现包含离线规划器、v9 资产采样、参考压缩页解码和独立 GPU 探针。
生产资产格式、设备驻留、光栅与加速结构仍使用原来的位置路径。

**建议先评估逐位无损的按页编码。** 在下面这份 ZorahFull 样本里，它仍可节省 26.096% 的位置区段字节，
解码后保持原顶点、共享点和包围信息。不同场景的收益差别很大。
OpenPBR 全场景只节省 960 B。固定精度网格会破坏细三角形，不适合直接用于生产。

## 数据边界

本地验证使用 Windows x64 Debug、RTX 5070 Ti、驱动 621.01、Slang 2026.18.2
与 Vulkan Validation Layers 1.4.363。两个 RHI 用例在 mapped、native 下分别运行。

| 输入 | 资产字节 | 选中页 / 总页 | 簇 | 顶点出现次数 | 三角形 | 采样内容 SHA-256 前 12 位 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| OpenPbrDefault | 7,231,375 | 69 / 69 | 1,475 | 125,468 | 176,296 | `935227fd0b9a` |
| MeetMat | 6,803,376 | 67 / 67 | 1,320 | 118,616 | 157,868 | `2094bb05607f` |
| Sponza | 27,471,643 | 503 / 503 | 5,491 | 484,241 | 504,729 | `b6c87ceb0460` |
| ZorahFull 抽样 | 54,921,584,816 | 1,543 / 1,463,564 | 30,741 | 2,903,850 | 2,263,435 | `a96f8c53b7a4` |
| ZorahFull 的 16 个完整 primitive | 同上 | 780 / 1,463,564 | 17,799 | 1,581,094 | 1,846,394 | `e9459cf0fd52` |

前三个输入为原始页。ZorahFull 的 Reference 页在既有 cook 时已丢弃 7 个位置尾数位。
**无损指逐位保留从这些页解码出的 FP32 XYZ**，无法还原早先的精度。
该版本与旧分支使用的资产不同。两组 ZorahFull 输入可能重叠，不能相加。

固定网格默认从根页和有实例引用的页面各等距取至多 512 页，每个 LOD 再取至多 32 页，合并去重。
完整 primitive 实验在含多个 LOD 且总页数为 2 到 128 的候选中按页数分层选取，包含各自的全部页。
所列哈希取自 `Manifest.json` 的 `selectedPayloadSha256`，按页 ID 升序对小端 uint32 页号和解码后字节求 SHA-256。
工具还保存头、使用的目录、固定样本、GPU 输入和导出几何的独立哈希。没有遍历或重写整个 ZorahFull 资产。

## 三种表示

### 固定网格

[CPU 编码器](../Source/Runtime/Scene/PositionEncoding.h) 与
[Slang 解码器](../Shaders/Modules/PositionEncoding.slang) 以整数网格为准。

- 16 B 网格头为三个 int32 原点和一个 int32 指数 `e`。指数范围为 −30 到 30。
- 每轴 `q = floor(p × 2^(-e) + 0.5)`，满足 `|q| ≤ 2^24`。
  存储相对各轴最小整数的非负差，最大为 `2^21 − 1`。越界即拒绝。
- 每点 8 B。X、Y、Z 依次占位 0–20、21–41、42–62。位 63 保留为零。
  先做整数加法，再转 FP32 并乘以 `2^e`。欧氏距离误差上界为 `sqrt(3) × 2^(e−1)`。
- 固定网格只检查可表示性。统计会保留它导致的拓扑错误。
  变换后的误差上界使用实例线性变换的 Frobenius 范数。

| ZorahFull 抽样 | 范围拒绝簇 | 原有效面塌缩 | 朝向点积 ≤ 0 的非退化面 | 原退化面恢复 | 最大物体空间偏移 |
| --- | ---: | ---: | ---: | ---: | ---: |
| −14 | 0 | 5,539 | 1,605 | 22 | 5.286e−5 |
| −16 | 0 | 1,034 | 202 | 6 | 1.322e−5 |
| −18 | 10 | 235 | 22 | 0 | 3.304e−6 |
| −20 | 3,066 | 38 | 0 | 0 | 8.260e−7 |

每行只对能装进该网格的簇统计三角形与误差。以 −16 为例，Sponza 的 5,491 个簇中
有 5,390 个超出网格范围。只看余下簇的错误数量会高估适用性。

### 共享域和逐点原值

[离线规划器](../Source/Runtime/Scene/AdaptivePositionEncoding.h) 从 −14 到 −24 尝试网格。
输入按稳定簇 ID、坐标空间和 LOD 标记。默认模式按同一空间的精确位置键合并传递域，匹配时将正负零视为同点。
同域簇共用指数，各自选择整数原点。显式链接总是合并域，跨空间时整域保留 FP32。
任何成员都必须满足以下条件。

- 开放边、非流形边、绕向异常边的端点以及退化三角形的顶点保留原位置。这样也保留了不同细分层级的 T 接缝。
- 每个顶点的物体空间偏移不超过 2e−5，每个非退化面的法线偏角不超过 1°，面积相对误差不超过 2%。
  禁止新增塌缩、朝向翻转或退化面恢复。
- 包括网格、掩码与附加数据在内，位置字节必须少于原有 FP32 三元组。
  默认模式采用首个合格指数。找不到所有成员都能接受的指数时，全域使用 FP32。输入非法时不发布部分结果。

启用 `allowLiterals` 后，每个簇可逐点保留 FP32。所有重复位置的每次出现都会受到保护，
包括其他 LOD 的内部顶点。未显式链接的簇可以独立选择指数。保护点已恰好落在网格上时仍可走整数解码。
对违反面约束的三角形，将发生偏移的角点改回原值，再检查所有相邻面，直到满足约束。
每次修复至少还原一个顶点。规划器选用总字节数最少的合格指数，同尺寸时取更细的网格。

混合簇的网格头之后是 `ceil(N/32)` 个 uint32 掩码，再跟 N 个 8 B 对和额外的 Z 字。
掩码为 1 时，原 X、Y 位模式占用该点的 8 B，原 Z 按顶点顺序追加。
GPU 用前缀置位计数定位 Z。总字节数为 `16 + 4 ceil(N/32) + 8 N + 4 L`，L 为保留原值的点数。

| 数据集 | 默认模式通过簇 | 混合模式通过簇 | 混合净省 B | 最大偏移 | 最大法线偏角 | 最大面积相对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenPbrDefault | 0 | 748 | 50,956 | 3.817e−7 | 0.0031° | 0.0072% |
| MeetMat | 0 | 1,022 | 127,096 | 2.337e−6 | 0.0298° | 0.0799% |
| Sponza | 16 | 2,375 | 163,684 | 1.997e−5 | 0.0149° | 0.0137% |
| ZorahFull 抽样 | 16,289 | 30,326 | 9,391,296 | 4.540e−6 | 0.895° | 1.703% |
| ZorahFull 完整 primitive | 2,736 | 17,769 | 5,508,680 | 4.769e−7 | 0.0434° | 0.114% |

上表误差向上取整，字节为簇级净值，尚未扣除页索引与对齐。两种自适应模式均未新增塌缩、反转、退化面恢复、
保护点偏移或重复位置分离。ZorahFull 抽样中混合模式仍移动了 42,947 个顶点。
有损生产计划必须覆盖同一空间下的所有簇和 LOD。抽样结果不能发布为全局计划。
还需要膨胀包围体和 LOD 误差界，重建受影响的法线锥，再验证实际视角的屏幕误差与反射。

### 逐位无损的完整位置区段

`maxPositionError = 0` 要求所有顶点的原始 XYZ 位模式一致，负零也要保留。
此时可逐页独立规划，任何相同坐标都不会分离。额外启用 `allowLiterals` 后，对每一页比较两种实际字节串。

1. 原始区段连续保存 FP32 XYZ，每顶点 12 B。
2. 索引区段以每簇一个 uint32 开头。最低位为 1 表示混合簇，为 0 表示连续 FP32 簇。
   高 31 位为相对区段起点的 32 位字偏移。各簇紧随其后，保持原顺序。

两者均补齐到 16 B。只有索引区段严格更小时才采用。探针从既有簇记录获得首顶点和顶点数，
在独立的调度表上传递这些数据。区段类型和长度记录在外部诊断头。下表仅计区段本身，
不含诊断头、额外页元数据、物理分配粒度或加速结构暂存空间。

| 输入 | 索引页 / 总页 | 原始区段 B | 实测区段 B | 净省 B | 比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenPbrDefault | 8 / 69 | 1,506,064 | 1,505,104 | 960 | 0.064% |
| MeetMat | 48 / 67 | 1,423,808 | 1,334,320 | 89,488 | 6.285% |
| Sponza | 170 / 503 | 5,813,600 | 5,699,440 | 114,160 | 1.964% |
| ZorahFull 抽样 | 1,516 / 1,543 | 34,855,424 | 25,759,392 | 9,096,032 | 26.096% |
| ZorahFull 完整 primitive | 779 / 780 | 18,977,664 | 13,566,240 | 5,411,424 | 28.515% |

两种描述符模式在每个输入上读回了全部顶点，包括整页 FP32 和索引页内的 FP32 簇。
逐项核对原始 XYZ 得到 **0 个不同的位**。独立复算各指数的位宽、掩码、原值、索引、补齐和整页选择后，
每个区段的字节也一致。数据来自计算着色器，尚未测量生产光栅、CLAS、流送时延、分配峰值或帧率。
不能把上表比例外推到整个资产或显存池。

## 复现

在仓库根目录运行。将 `$build` 指向已配置的构建目录。需要 Python 3.11 或更高版本、
NumPy 和支持描述符堆的 Vulkan 设备。指定已有 v9 资产，不需要重新烘焙。
三个工具输出目录和 CPU 报告目录必须是新路径。将 Reference 页交给同一次构建的
`MetallicMeshletCook` 做只读解码。原始页可以省略 `--cooker`。

```powershell
$build = 'build'
$asset = 'Asset/Sponza/glTF/Sponza.gltf.meshstream.bin'
$cook = "$build/Source/MetallicMeshletCook.exe"
$root = Join-Path $PWD '.cache/positions-run1'
function Invoke-PositionCheck($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}
Invoke-PositionCheck python -B -O tests/tools/TestMeshletPositionInputs.py -v
Invoke-PositionCheck python -B Tools/ValidatePositionEncoding.py --asset $asset --samples 512 --cooker $cook --output "$root/fixed"
Invoke-PositionCheck python -B Tools/ExportAdaptivePositionFixture.py --sample-report "$root/fixed/Report.json" --cooker $cook --output "$root/selected"
Invoke-PositionCheck python -B Tools/ExportAdaptivePositionFixture.py --sample-report "$root/fixed/Report.json" --complete-primitives 16 --cooker $cook --output "$root/complete"
```

第二次导出适合有多层级 primitive 的资产。上表的 ZorahFull 完整样本取 16 个。
本地还对其他三份资产使用上限 256 分别选中 2、3、72 个。与完整性筛选无关时只运行 `selected`。

CPU 用例在现有 `MetallicSceneTests` 内由 GoogleTest 注册（包含 `GeometryAttributes.*`、`PositionEncoding.*`、`AdaptivePositionEncoding.*` 与 `AdaptivePositionFixture.*`）。CTest 只识别可执行目标名，
可在新 PowerShell 会话中用 `GTEST_FILTER` 选取用例。读取外部 Zorah 探针的 `GeometryAttributes.ZorahProbesMatchIndependentResidentImport` 需设置 `METALLIC_ZORAH_Z2_PROBES`（未设置时按 [`tests/KnownSkips.json`](../tests/KnownSkips.json) 跳过）。
下列命令筛选这次新增的 18 项位置用例（加上 `*GeometryAttributes*` 可运行全部 34 项本地几何与位置用例）。两项 RHI 测试需要 `--rhi-bindless`，缺设备或跳过均视为未验证。

```powershell
$env:GTEST_FILTER = '*PositionEncoding*:*AdaptivePositionFixture*'
Invoke-PositionCheck ctest --test-dir $build -R '^MetallicSceneTests$' --no-tests=error -V
Remove-Item Env:GTEST_FILTER
Remove-Item Env:METALLIC_POSITION8_PROBE -ErrorAction SilentlyContinue
foreach ($set in 'selected', 'complete') {
    $env:METALLIC_ADAPTIVE_POSITION8_FIXTURE = "$root/$set/Clusters.bin"
    $env:METALLIC_ADAPTIVE_POSITION8_OUTPUT = "$root/$set/cpu"
    Invoke-PositionCheck "$build/tests/MetallicSceneTests.exe" '--gtest_filter=AdaptivePositionFixture.*' "--gtest_output=xml:$root/$set/cpu.xml"
    [xml]$scene = Get-Content "$root/$set/cpu.xml" -Raw
    $fixture = @($scene.SelectNodes('//testcase'))
    if ($fixture.Count -ne 1 -or $fixture[0].name -ne 'PayloadAdmissionAndBoundaryReadback' -or $fixture[0].result -ne 'completed') {
        throw "Adaptive fixture did not run"
    }
    $hasFixed = (Get-Content "$root/fixed/Report.json" -Raw | ConvertFrom-Json).gpuRecords -gt 0
    if ($set -eq 'selected' -and $hasFixed) { $env:METALLIC_POSITION8_PROBE = "$root/fixed/GpuInputs.bin" }
    foreach ($mode in 'mapped', 'native') {
        $env:METALLIC_SLANG_DESCRIPTOR_MODE = $mode
        Invoke-PositionCheck "$build/tests/MetallicRHITests.exe" --rhi-bindless --rhi-validation '--gtest_filter=*position_encoding_*' --output-dir "$root/$set/$mode" "--gtest_output=xml:$root/$set/$mode.xml"
        [xml]$results = Get-Content "$root/$set/$mode.xml" -Raw
        $cases = @($results.SelectNodes('//testcase'))
        if ($cases.Count -ne 2 -or @($cases | Where-Object { $_.result -ne 'completed' -or $_.status -ne 'run' }).Count) {
            throw "Incomplete GPU verification in $mode"
        }
    }
    Remove-Item Env:METALLIC_POSITION8_PROBE -ErrorAction SilentlyContinue
}
```

### 检查输出

- [固定网格工具](../Tools/ValidatePositionEncoding.py) 的 `Report.json` 记录四个候选。
  `GpuInputs.bin` 为 `POS8GPU1`、uint64 记录数和每条 36 B 的原始 XYZ、网格、编码对。
  只输出可表示的 −16 和 −18 候选。若没有任何可编码记录，则省略 `METALLIC_POSITION8_PROBE`。
- [导出工具](../Tools/ExportAdaptivePositionFixture.py) 的 `Clusters.bin` 为 `POS8DOM1`、
  uint64 簇数和按页排列的簇。每簇先存两个 uint64（页号左移 32 位加页内簇号、primitive ID），
  再存三个 uint32（LOD、顶点数、索引数），最后为 FP32 XYZ 与 uint32 索引。
  所有整数均为小端。`Manifest.json` 记录所选页和所有输入哈希。
- `--decode-reference-pages <asset> <new-file>` 从标准输入读取严格递增的十进制页 ID，每行一个。
  新文件为 `POS8REF1` 和 uint32 页数。每条依次为 uint32 页号、uint32 字节数和解码后页面。
  工具核对身份、长度、属性、几何范围和文件末尾。发生错误必须丢弃未完成的输出。
- CPU 输出 `Report.json` 和 `Literals/Report.json`。拒绝位是各候选失败原因的并集，
  不能作为互斥分类。网格探针的读回文件 `PositionEncoding.xyz32f` 先存 65,540 个合成结果，
  再存可选固定样本、162 个混合合成结果和通过准入的混合输入。各段范围见 `PositionEncoding.json`。
- `ExactPages/Sections.bin` 以 `POS8PG01` 开头。每页先存五个 uint32（页号、簇数、顶点数、
  是否有索引、区段字数），再存实际上传的区段。`ExactPages/PositionEncoding.xyz32f`
  按原始簇顺序包含全部位置。两个探针均保存输入 SPIR-V 和读回摘要，并检查每次调度尾部的哨兵。

## 议题 #69 收口状态与回退 BLAS 工作区释放

原挂起分支 `modernization_/meshlet-compression` 中的三块工作已拆分合入 `modernization`，该分支在本地与远端均已删除（全部 6 个 `codex/issue-69-*` 跟踪分支已通过 PR #97、#98、#99、#109、#113、#114 合入，其中 `codex/issue-69-tests-streaming-gpu-regressions` 的三项流送回归修复已通过 PR #99 以 squash 合并 `bee83178` 落地）：

| 议题 #69 拆分项 | 原提交 | 主线落地 PR | 结论与文档 |
| --- | --- | --- | --- |
| 回退 BLAS 构建工作区释放与预算验证 | `e88bd04c9` | PR #98 (`e06a12fc`)、PR #99 (`bee83178`)、PR #109 (`57232da8`) | 已进入主线；见下文实测峰值下降与验证命令 |
| 自适应位置编码、v9 资产验证与 GPU 探针 | `8d8bbe4bb` | PR #97 (`d705c71b`)、PR #113 (`8a70deef`) | 已进入主线；见本文上文格式、实测表与复现步骤 |
| 32 位关节切线帧候选 | `349ab5641` | PR #114 (`12438fb5`) | **明确决策：不合入生产**；保留现有 8 B 独立压缩格式，见 [`MeshletTangentFrames.md`](MeshletTangentFrames.md) |

### 回退 BLAS 工作区释放与峰值下降（PR #98）

[`MeshletStreamRuntime`](../Source/Runtime/Render/Streamer/MeshletStreamRuntime.cpp) 与
[`MeshletStreamInitialLoader`](../Source/Runtime/Render/Streamer/MeshletStreamInitialLoader.cpp) 将回退 BLAS 的一次性构建工作区（reference、scratch、build-info、destination 以及 GPU 分配器临时元数据/选择缓冲）通过命令级租约共享给已提交的批次；最后一批次被接受后，运行时立即放弃自身引用，待 GPU 完成提交并退休后释放整块工作区，同时保留输出 BLAS 与已发布地址表。

PR #98 在 Windows x64 Debug、RTX 5070 Ti、Vulkan Validation Layers 下的前后对照（基线 `ebce3387`，mapped 与 native 描述符模式结果一致）：

| 夹具 | 释放前 | 释放后 | 差值 |
| --- | ---: | ---: | ---: |
| Direct build 稳定后存活工作区 | 1,792 B | 0 B | −1,792 B |
| GPU allocation 稳定后存活工作区 | 256 B | 0 B | −256 B |
| 4 个 Bunny 根页，初始加载交接时存活工作区 | 3,488 B | 0 B | −3,488 B |
| 同上，双运行时重叠峰值（tracked device-local） | 211,196,256 B | 211,192,768 B | −3,488 B |
| 同上，双运行时重叠峰值（tracked total） | 212,676,448 B | 212,672,960 B | −3,488 B |

首次构建期间仍需完整工作区；上述重叠高水位差值不含 VMA 块余量与驱动/SDK 内部分配。在更大场景上，[`ZorahFullRootAudit.md`](ZorahFullRootAudit.md) 记录的 ZorahFull 首帧回退构建完成后释放了 **60,859,616 B** 工作区。

复现回退 BLAS 释放、内存预算与流送回归验证（在 `mapped` 与 `native` 下均应通过，0 跳过、0 VUID）：

```powershell
foreach ($mode in 'mapped', 'native') {
    $env:METALLIC_SLANG_DESCRIPTOR_MODE = $mode
    & "$build/tests/MetallicRHITestsCore.exe" --rhi-bindless --rhi-validation '--gtest_filter=*unified_memory_budget'
    if ($LASTEXITCODE) { throw "Memory budget test failed in $mode" }
    & "$build/tests/MetallicRHITestsStreamingRT.exe" --rhi-bindless --rhi-validation `
        '--gtest_filter=*stream_clas_cut_readiness:*stream_initial_loading:*stream_rt_representation_lifecycle:*stream_blas_gpu_allocator:*meshlet_stream_clas_pool_build:*stream_lod_pipeline_cache_persistence'
    if ($LASTEXITCODE) { throw "Streaming BLAS/CLAS regression tests failed in $mode" }
}
```
