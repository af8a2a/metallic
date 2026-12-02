# Metallic 离屏渲染采集

## 从现有入口选择

- **VSM／实时 LookDev 或 Sponza。** RHI fixture `virtual_shadow_map_acceptance` 的 `diagnostic` 模式按 `captureFrames` 写入 `<case>-<frame>.png`，提供最终 SDR 预览及可选的中间产物。用 `cameraMotion` 生成按帧号的正弦平移，或用 `events` 在指定执行帧应用 `camera` 等输入。只有真实切镜才设置 `cameraCut`。清空 `comparisonFrames` 可以省去 fixture 内额外的强制重画对照。`temporalJitter` 按目标场景显式设置。fixture 强制手动曝光；`--core-only` 会移除 DLSS，按验证目标选用。[VSM 验收协议](../../../../Documentation/VirtualShadowMapsP5.md) · [Vulkan fixture](../../../../tests/rhi/VirtualShadowMapAcceptanceTests.cpp)
- **材质或光线追踪 HDR。** 从已有 case 起步，用 `METALLIC_MATERIAL_BASELINE_CASES` 选择 manifest，运行 `--gtest_filter=RHIRendering.material_phase0_baseline`。保持 `timingFrames > 0` 和 `frames > warmupFrames + timingFrames`，将要配对的 `captureFrames` 放在计时区外。需要运动时，按 `cameraFrames` 指定 `frame`、`node`、`camera` 及必要的 `cameraCut`；使用 RenderView 历史时，配置 `useRenderView` 与初始相机所在的 `renderViewCameraNode`。在 `MaterialBaseline.json` 验证指定输出的每一帧及 format/extent/bytes，用原始线性 HDR 读回做统计。额外的 `captureOutputs` 在主循环之后另行执行，时域配准所需的同帧深度和运动矢量应另走同执行的读回路径。[现有 case](../../../../LookDev/MaterialSystem/Cases.json) · [Material Baseline](../../../../Tools/Perf/MaterialBaseline.md) · [Vulkan fixture](../../../../tests/rhi/MaterialBaselineTests.cpp)
- **单个执行的资源、ROI 或站点检查。** 用 `metallicctl` 的 `object.get resources`、`inspect texture` 或 `capture batch` 根据资源和 checkpoint 采集，核对 evidence stamp 的执行身份。运行中连续提交多个请求会命中各自的下一次可用执行，无法据此建立确定性帧序列。[Debug Control Plane](../../../../Documentation/DebugControlPlane.md)

### VSM LookDev 的最短 A/B 示例

此示例比较 VSM 缓存路径与强制重画，采用无 DLSS 的 LookDev、固定曝光、相同 jitter 和相机运动。复用与当前 checkout 匹配的 Windows `MetallicRHITests.exe`。GPU 运行需要相应 Vulkan 能力、资产及验证层。

```powershell
$exe = (Resolve-Path 'build-ci/tests/MetallicRHITests.exe').Path
$run = Join-Path (Get-Location).Path ('.cache/render-comparison/' + [guid]::NewGuid().ToString('N'))
$spec = Join-Path $run 'spec'
python -B Tools/Perf/PrepareVirtualShadowMapAcceptance.py $spec --mode diagnostic --frames 32 --case LookDev --core-only --motion 0.05
if ($LASTEXITCODE -ne 0) { throw 'VSM case preparation failed' }

$case = Get-Content -Raw -LiteralPath (Join-Path $spec 'LookDevCases.json') | ConvertFrom-Json
$case.cases[0].captureFrames = @(16, 17, 18, 19)
$case.cases[0].comparisonFrames = @()
$case.cases[0].temporalJitter = $true
[IO.File]::WriteAllText((Join-Path $spec 'A.json'), ($case | ConvertTo-Json -Depth 100))
$case.cases[0] | Add-Member -NotePropertyName events -NotePropertyValue @(@{frame=0; forceShadowRedraw=$true})
[IO.File]::WriteAllText((Join-Path $spec 'B.json'), ($case | ConvertTo-Json -Depth 100))

$previousCase = $env:METALLIC_VSM_ACCEPTANCE_CASES
try {
    foreach ($arm in 'A', 'B') {
        $env:METALLIC_VSM_ACCEPTANCE_CASES = Join-Path $spec "$arm.json"
        $out = Join-Path $run $arm
        & $exe --gtest_filter=RHIRendering.virtual_shadow_map_acceptance --rhi-bindless --rhi-validation --output-dir $out *> (Join-Path $run "$arm.log")
        if ($LASTEXITCODE -ne 0) { throw "VSM $arm failed. See $run/$arm.log" }
        $report = Get-Content -Raw -LiteralPath (Join-Path $out 'VirtualShadowMapAcceptance.json') | ConvertFrom-Json
        if ($report.status -ne 'passed' -or ($report.cases[0].captures.frame -join ',') -ne '16,17,18,19') {
            throw "Incomplete VSM capture $arm in $run"
        }
    }
}
finally {
    $env:METALLIC_VSM_ACCEPTANCE_CASES = $previousCase
}

python -B .agents/skills/metallic-render-comparison/scripts/CompareRenderFrames.py `
    (Join-Path $run 'A') (Join-Path $run 'B') --prefix-a LookDev- --prefix-b LookDev- `
    --fps 32 --output (Join-Path $run 'video')
if ($LASTEXITCODE -ne 0) { throw "Video encoding failed in $run" }
```

调整到能复现问题的帧窗口。报告中核对实际内部尺寸、读回和两份 manifest 的事件差异。运行时变更由 `events` 应用，初始 `resolvedGraph` 无法证明事件已发生。必要时用相关 pass 的逐帧记录确认实际状态。

## 需要专用采集时

当现有 fixture 会改变被测行为时，先找目标 pass 的 RHI 用例，再通过作用域受限的诊断入口接入 `RenderGraphPreviewRenderer`。按原 graph 和 SDK 配置创建离屏 preview，保持 `SceneDocument` 与 `RenderView` 在绑定期存活。每个变体使用新的 history，同一变体在循环中保留 view 与 graph。每步设置相机／场景状态，执行一次目标 graph，按提交的帧号记录完成的读回。用 `readbackBytes()`、`readbackFormat()` 和实际尺寸保存原始输出。明确 SDR 输出契约后才用 `pixels()` 导出预览。需要同帧辅助资源时用同一执行的 readback 或 observer，保留 execution ID。[Preview API](../../../../Source/Runtime/Render/RenderGraph/RenderGraphExecutor.h) · [现有 PNG 用例](../../../../tests/rhi/OpenPBRLookDevTests.cpp)

固定时间源前先检查目标 pass。自动曝光支持正值 `adaptationDeltaSeconds` 覆盖适应步长。亚像素横移可从 `2 * depth * tan(verticalFov / 2) / renderHeight` 估算指定参考深度处每内部渲染像素的世界空间宽度，沿相机右轴平移 eye 和 center，并验证实际位移。最终显示像素受内部尺寸和升频影响。[Auto Exposure 实现](../../../../Source/Runtime/Render/RenderPass/BuiltinPass/AutoExposurePass.cpp)
