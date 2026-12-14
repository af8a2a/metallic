# M8 — Unified Ray Material Execution

对应外部路线图 **M8 / Phase 17**。resident 场景的 OpenPBR/Slab ray-hit 路径与 VBuffer primary 继续使用同一个 Material Program / Value IR / Closure 实现；M8 将二次命中的求值与准备边界显式化，提供经过 GPU 验证的有界 Program 分类队列 `RayMaterialQueue`，并在 `ScenePathTracePass` 中接入可切换的 OpenPBR/Slab 二次命中生产消费者（默认关闭，不改变普通渲染默认调度策略）。

## 命中点执行

`Shaders/Modules/RayMaterialExecution.slang` 是无资源的执行契约。`RayMaterialWork` 携带命中点的 Surface context、实例参数/资源引用、出射方向、path ID、seed 和 bounce。context 保存稳定 authored TBN、UV、front face 和本次 ray cone 投影出的纹理 footprint。

`evaluateRaySurface` / `evaluateRayFiber` 调用既有静态泛型 Material Program；随后 `prepareRaySurface` / `prepareRayFiber` 以本次 `wo` 创建临时 PreparedClosure。work 不存放屏幕坐标、Closure cache、PreparedClosure 或资源 provider。材质输入在每次命中重新解析，不能继承 raster primary 的静态 Program 特化。

- OpenPBR ray path 使用 `SceneOpenPBRMaterialProgram`，与 VBuffer 共享 Value IR、纹理求值、Single/Mix/Layer lowering 和 Closure。nested IOR、体积衰减及 path continuation 留在积分器。
- 两条现有 ray path 的 Fiber 分支使用相同通用执行契约和 RTXCRChiang Program。DOTS/triangle 的稳定 TBN、UV 和 ray footprint 转成 Fiber context，未提供的半径、strand parameter 和横截面 h 不伪造有效位。
- 当前为 Radiance transport。Fiber 的 projected scattering、weighted sample 与已有 MIS 近似保持不变，不额外套 Surface `NdotL`。
- legacy Standard Surface BSDF 仍是兼容积分器；完整 Value/Closure IR 的 Surface 执行后端是 OpenPBR/Slab。M8 不将旧模型的散射数学替换成 OpenPBR。

## Coverage

RT candidate、raster winner 和 opaque shadow 继续消费同代的独立 Coverage Program。OpenPBR 的 BLEND 续射概率和透明阴影衰减同样调用 `evaluateSceneCoverage(...).opacity`，不再在消费者中重复实现 alpha 读取。自定义 Coverage 仍只允许 MASK Surface，BLEND 使用共享 legacy evaluator 的实例 alpha × 纹理 alpha。

MASK 的候选接受、BLEND 的随机续射/透过率是不同消费者语义；共享 opacity 和 cutoff 并不表示把所有阴影改成相同输运算法。alpha layer 上限、直线连接的透明阴影近似以及现有 OMM 动态 Coverage 禁用策略均保持既有契约。

## Program 分类队列

运行时 `RayMaterialQueue`（`Source/Runtime/Render/Material/RayMaterialQueue.{h,cpp}`）和 `Shaders/Features/PathTracing/RayMaterialQueue.slang` 提供 `rayMaterialResetMain` → `rayMaterialCountMain` → `rayMaterialPrefixMain` → `rayMaterialScatterMain` 四个 ComputeKernel，显式同步读写。分类表由**完整 `MaterialProgramKey` 相等比较**构建（包含 `definitionHash`、`irHash`、`specializationSignature`、`domain`、`qualityProfile`、`targetCapabilities`）；实例参数与 Closure Family 不能代替 Program 身份。

| 数据 | 契约 |
| --- | --- |
| Hit key，16 bytes | `materialIndex`、`pathIndex`、64-bit material generation（`generationLo`, `generationHi`） |
| Bin，16 bytes | `offset`、`count`（accepted）、`attempted`、`overflow` |
| Indices | 回指原始 hit/work（`pathIndex`）；排队不会用 slot 覆盖 path ID 或 seed |
| Status，4×uint | `[0]` miss、`[1]` 无效材质/程序、`[2]` 过期 generation、`[3]` 容量溢出丢弃数 |
| Frame status，48 bytes | `RayMaterialQueueFrameStatus`：跨 bounce/sample 聚合错误计数、接受数、最大请求数、声明容量、首个出错 bounce、64-bit generation 与 host 校验标记 |
| 容量 | 1…4096 个 Program；hit 和队列容量各最多 4,194,240（`65535 * 64`）；允许空 hit / 零容量 |

前缀分配只使用声明容量，GPU 原子 scatter 不越界；溢出按 Program 顺序保留受限数量，bin 内顺序不保证稳定。任何 invalid / stale / overflow 都要求调用者报告失败或完整重试，不得把部分结果当作完整帧。miss 是正常的未命中记录。

`Features/PathTracing/RayMaterialQueue` 的 4 个入口已注册到 `Source/Runtime/Render/Core/BuiltinShaderRequests.h` 与 `Source/Runtime/Render/Core/NativeShaderWarmupRequests.h`，且不再在 `Tools/ShaderWarmup.cpp` 或 `Source/Runtime/Render/Core/SlangWarmupSchedule.h` 中被过滤或特殊排除，随完整 warmup 请求列表统一预热并进入 SPIR-V 缓存身份验证。

## 生产消费者

### 接入位置与默认开关

- **生产消费者位置**：`ScenePathTracePass`（`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePass*.{h,cpp}`）与专用 4 阶段计算着色器 `Shaders/Features/PathTracing/OpenPBRRayMaterialQueue.slang`，通过 `SceneRayMaterialResourceParameters`（464 bytes，保留 `SceneResourceParameters` 前缀）绑定。
- **默认开关状态**：pass 属性与运行时设置 `rayMaterialQueue` 默认 **`false`**（变更时触发 `rebuildGraph = true`）。未开启时路径追踪保持既有 fused loop / split primary / wavefront 策略，零默认行为回退或冷启动开销变化。
- **支持范围**：独立 compute ray-query OpenPBR/Slab 路径追踪（`bsdf="openpbr"`、`traversalBackend="rayQuery"`、`cacheMode="off"`、`debugView="final"`、`exportDenoiserGuides=false`、`splitPrimaryGuides=false`、`wavefrontPathTrace=false`、无 `diagnosticPixels`、无程序化 Groom 曲线段，且总像素数 `width * height <= 4,194,240`）。不支持的组合在 `prepare()`/`compile()`/`execute()` 边界显式返回 `Error::Unsupported` 并输出诊断。
- **容量覆盖**：可选 pass 属性 `rayMaterialQueueCapacity`（非负整数，`<= 4,194,240`），默认等于 `width * height`，允许回归测试强制缩小容量验证溢出诊断契约。

### 执行管线与逐位一致性

开启 `rayMaterialQueue = true` 后，对每个 sample（`0 .. samples-1`）：

1. `openPbrRayMaterialPrimaryMain`（`8×8`）：在 `sample == 0` 初始化 48-byte `rayMaterialQueueStatus`（reflected `HostReadback` buffer）；对 `sample > 0` 汇入前一样本的 primary aerial perspective 并延续 path-owned `seed`；执行 depth 0 追踪与 alpha-blend 穿透循环并写入每像素 `PathState`（80 B）、`Ray`（32 B）与 `InteriorStack`（64 B）。
2. 对每个二次 bounce（`1 .. maxDepth-1`）：
   - `openPbrRayMaterialTraceMain`（`64×1`）：执行 `traceClosestWithRawHit`，按与 fused 路径一致的顺序处理 miss 辐射、specular hit distance、ray cone 传播、体积衰减与 alpha-blend 穿透；为存活的二次命中写出 `RayMaterialHitKey(materialIndex, pathIndex, generationLo, generationHi)` 与 `StreamRawHit`，其余路径写 miss 哨兵 `0xffffffffu`。
   - `RayMaterialQueue::classify`：使用当前不可变 `MaterialBindingGeneration` 构建的完整 `MaterialProgramKey` 映射表（按 `generation->serial()` 缓存，并在提交的 `CommandBuffer` 上 `retainResource(binding)` 直至 GPU 完成），将全部二次命中归类到有界 Program bin 中。
   - `openPbrRayMaterialShadeMain`（`64×1`，派发 `max(1, ceil(capacity / 64))` 组）：线程 0 将本 bounce 的 `status[0..3]` 与各 bin 的 accepted/attempted 聚合至 `rayMaterialQueueStatus`；若 `invalid | stale | overflow != 0` 则立即中止着色，不消费部分命中；否则按 `indices[0..capacity-1]` 的 Program bin 紧凑顺序消费命中，重新解码 `StreamRawHit` 并执行 Fiber / custom Slab / OpenPBR 表面着色，写回更新后的 `PathState`、`Ray`、`InteriorStack` 与推进后的 `seed`。
3. `openPbrRayMaterialResolveMain`（`8×8`）：检查 `rayMaterialQueueStatus`；若任意错误计数非零则将 `output.color` 清零且不写入 `historyCurrent`，绝不输出部分帧；否则完成最后一个样本的 aerial perspective、按 `samples` 平均并写出线性 HDR / 累积输出。

由于排队仅改变二次命中在线程间的分组调度顺序，不修改每路径独立的 `seed`、ray cone、interior stack、浮点加法顺序或表面求值公式，无溢出/无过期时输出与 fused OpenPBR/Slab 路径**逐位一致（bit-exact）**。

### 失败与重试语义

- **同步与非重叠保护**：启用 `rayMaterialQueue` 时 `ScenePathTracePass::supportsFrameOverlap()` 返回 `false`，并在 stage 执行后对 `rayMaterialQueueStatus` 显式插入 `ComputeShader::ShaderWrite → Host::HostRead` barrier。
- **帧级诊断（拒绝静默部分帧）**：
  - `RenderGraphPreviewRenderer::render()` 在 GPU 等待完成后立即读取并调用 `readAndValidateRayMaterialQueueStatus()` 校验所有活跃节点的 `rayMaterialQueueStatus`。若发生：
    - **Overflow**（`overflow > 0`）：记录 `spdlog::error`、填充 `lastLog`（含 `overflow`、`dropped`、`capacity`、`maxAttempted`、`accepted`、`bounce`、`generation`）、清空 `pixels` / `rawReadback`，返回 `Error::OutOfMemory`。
    - **Stale generation**（`stale > 0`）：记录 `spdlog::error` 与重试诊断，清空输出，返回 `Error::Failure`，要求调用方以刷新后的 `MaterialBindingGeneration` 完整重试整帧。
    - **Invalid material/program**（`invalid > 0`）：记录 `spdlog::error` 与诊断，清空输出，返回 `Error::InvalidArgument`。
  - 直接使用 `RenderGraphExecutor`（不经过 `RenderGraphPreviewRenderer`）的调用方既可在提交等待后读取 `outputResource("<Pass>.rayMaterialQueueStatus")`，也会在未消费状态而继续提交下一帧时由 `ScenePathTracePass::execute()` 检出未校验的错误并失败返回。
  - 诊断上报后状态被标记为已校验；当调用方恢复合法容量或刷新材质代后，下一帧完整重试可立即正常恢复。

## 验收

- **基础分类原语与帧内过期代重试**：`RHIRendering.ray_material_execution_queue`（`tests/rhi/RayMaterialTests.cpp`）覆盖完整 `MaterialProgramKey` 分类、Surface/Slab/Fiber 双 bounce 独立上下文、path-owned RNG、分组前后逐位一致、miss/invalid/stale/overflow/零容量/尾组，以及**帧内过期 generation 拒绝 + 刷新代完整重试逐位一致**（低 32 位与高 32 位递增）。
- **生产消费者 HDR 一致性与溢出诊断回归**：`RHIRendering.ray_material_queue_scene_parity_and_overflow`（`tests/rhi/RayMaterialTests.cpp`）验证 `rayMaterialQueue` 默认 `false`、多 Program（OpenPBR + SingleSlab + 相机后方隐藏 DualSlab 发光面）场景下 `1spp/d1`、`1spp/d3`、`4spp/d3` 相对 fused 路径的**逐位线性 HDR 一致**、强制 `rayMaterialQueueCapacity = 8` 与 `0` 时立即以 `Error::OutOfMemory` 失败且 `lastLog` 含显式溢出诊断（无部分像素返回）、恢复容量后完整帧逐位恢复、非法配置（`bsdf=standard`、`cacheMode=sharc`）显式拒绝，以及 0 Vulkan validation errors。
- **Shader Warmup 覆盖**：`MetallicShaderWarmupStartupTests` 与 `MetallicShaderRequestsTests` 验证完整 warmup 列表包含全部 4 个 `Features/PathTracing/RayMaterialQueue` 入口且 ABI 完备；`MetallicShaderCompiler --filter Features/PathTracing/RayMaterialQueue.` 0 失败。

常用验证命令（Windows x64 RelWithDebInfo，`mapped` 与 `native` 描述符模式均须通过）：

```powershell
# 1. Warmup 列表与编译验证
.\build-ci\bin\MetallicShaderCompiler.exe --list --filter RayMaterialQueue
.\build-ci\bin\MetallicShaderCompiler.exe --filter Features/PathTracing/RayMaterialQueue.

# 2. CPU 单元测试（Warmup 目录与 Native ABI）
.\build-ci\bin\MetallicShaderWarmupStartupTests.exe
.\build-ci\bin\MetallicShaderRequestsTests.exe --gtest_filter="*RayMaterial*:*EveryBuiltinCompute*:*SingleSampleGuide*:*HZBSPDWarmup*"

# 3. GPU 回归（需在 mapped 与 native 两种 METALLIC_SLANG_DESCRIPTOR_MODE 下执行）
.\build-ci\bin\MetallicRHITestsMaterial.exe --rhi-bindless --rhi-validation --gtest_filter="RHIRendering.ray_material_execution_queue:RHIRendering.ray_material_queue_scene_parity_and_overflow"
```
