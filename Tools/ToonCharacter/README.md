# Metallic / GF2 Toon Character Asset Validator

`ValidateToonCharacter.py` 是面向 Metallic（GPU-Driven VisibilityBuffer + MeshletStream + Slang + OpenPBR + `ToonFaceComposite`）与《少女前线2：追放》（GF2）品质标准的**确定性角色资产规则检查器**。脚本以硬阈值强约束可机检的制作边界，并输出含 `rule`、`metric`、`threshold` 与 `fix` 的结构化 JSON，供 AI 建模/精修 Agent 在闭环中自动修复。

配套不可脚本化工艺规范与 5 视角视觉迭代指南见 Skill：[metallic-toon-character-craft](../../.agents/skills/metallic-toon-character-craft/SKILL.md) · 引擎侧渲染契约见 [ToonFaceCompositeParameters.h](../../Source/Runtime/Render/Core/ToonFaceCompositeParameters.h) 与 [VisibilityBufferToonOverlayShade.slang](../../Shaders/Features/VisibilityBuffer/VisibilityBufferToonOverlayShade.slang)。

## 1. 快速用法

```powershell
# 1) 检查 Metallic 风格化场景清单（自动解析多源 .glb/.gltf、.material、8-bit toonSurfaceMask 与 40mm/48mm 深度窗）
python -B Tools/ToonCharacter/ValidateToonCharacter.py Asset/LookDev/GroomShowcase/LocalCharacters/GeminiToon.metallic_scene.json --profile metallic-toon

# 2) 检查 DCC / AI 导出的整人 .glb / .gltf / .obj
python -B Tools/ToonCharacter/ValidateToonCharacter.py path/to/character.glb --profile gf2-hero --json

# 3) 检查单个模块化部件（头发 / 上衣 / 靴子 / 武器）
python -B Tools/ToonCharacter/ValidateToonCharacter.py path/to/part.glb --profile part

# 4) 严格门禁（任意 Warning 也返回退出码 1）
python -B Tools/ToonCharacter/ValidateToonCharacter.py path/to/character.glb --fail-on-warn
```

退出码：`0` = PASS / WARN（0 ERROR）；`1` = FAIL（存在 ERROR，或 `--fail-on-warn` 下存在 WARNING）；`2` = 参数或输入读取失败。

## 2. Metallic `toonSurfaceMask` 8-bit 语义契约速查

来自 [ToonFaceCompositeParameters.h](../../Source/Runtime/Render/Core/ToonFaceCompositeParameters.h)：

- `bits [2:0]` 表面语义类：`0 = None（布料/道具）`、`1 = FaceSkin`、`2 = BodySkin`、`3 = EyeLiner`、`4 = Eyebrow`、`5 = Eyelash`、`6 = HairBangs`、`7 = HairMain`
- `bit [3]` 风格化标记：`8`（`kToonSurfaceStylizedBit`）
- `bits [7:4]` 描边分组 ID：`0..15`（`0` = 禁用描边；`EyeLiner=11`、`Eyebrow=12`、`Eyelash=13` 必须保持 `group=0`）
- 透视深度窗（[VisibilityBufferToonOverlayShade.slang](../../Shaders/Features/VisibilityBuffer/VisibilityBufferToonOverlayShade.slang)）：`EyeLiner <= 40mm`（`minFacingCos = 0.50`）、`Eyebrow / Eyelash <= 48mm`（`minFacingCos = 0.20 / 0.18`）

## 3. Profile 档位与核心规则

| Profile | 适用场景 | 推荐活跃面数 | 硬性上限 | 强制核心语义拆分 | 眼部多层 & 40/48mm 深度窗 |
| --- | --- | --- | --- | --- | --- |
| `gf2-hero`（默认） | GF2 级展示主角 / 精修标杆 | `25,000 ~ 130,000` | `300,000` | 是 | 是 |
| `metallic-toon` | Metallic 风格化角色 LookDev | `10,000 ~ 150,000` | `300,000` | 是 | 是 |
| `part` | 单个模块化部件（发/衣/靴/武器） | `1 ~ 45,000` | `150,000` | 否 | 否 |

检查覆盖 18 项确定性规则：`scale-meters-height`、`symmetry-centering`、`transform-scale-clean`、`triangle-budget`、`mesh-integrity`、`tangent-frame-mikktspace`、`density-allocation`、`role-partitioning`、`metallic-toon-surface-mask`、`eye-layer-stack`、`cull-alpha-isolation`、`uv0-quality-and-xatlas`、`uv1-special-channels`、`uv7-smooth-normals`、`normal-regime-by-role`、`vertex-color-outline-width`、`skinning-max4-weights`、`texture-resolution-tier`、`albedo-delighting-check`、`orm-channel-sanity`。

## 4. 自测

```powershell
python -B -m unittest Tools/ToonCharacter/TestValidateToonCharacter.py -v
```

## 5. 启动和导入 Lisbeth GF2

### 从 GitHub Release 初始化

在包含 `GF2Toon` 的 Metallic 工作区中选择 Codex 动作 **HighQualityCharacter - Lisbeth GF2 Toon**。它会先构建查看器，再以 `--character lisbethgf2 --pose bind` 启动。[lisbeth-gf2-v1](https://github.com/af8a2a/metallic/releases/tag/lisbeth-gf2-v1) 提供运行资产，着色器和材质定义随工作区代码提供。GitHub 自动生成的该标签源码快照早于这次着色器移植。

构建 `Metallic`、`LookDev` 或 `HighQualityCharacter` 会运行一次 `MetallicInitializeAssets`，增量构建也会校验。初始化脚本只需要 Python 3 标准库。可从仓库根目录按需单独执行下列命令。

```powershell
# 自动安装或修复
python -B scripts/InitializeProject.py
# 只做离线校验，缺失或不匹配时返回非零
python -B scripts/InitializeProject.py --check
# 使用手动下载的原始 ZIP 离线安装
python -B scripts/InitializeProject.py --archive ./lisbeth-gf2-v1-runtime.zip
# 也可在已配置的构建树中单独执行初始化目标
cmake --build build-relwithdebinfo --target MetallicInitializeAssets
```

[清单](LisbethGF2.release.json) 固定标签、ZIP 和每个文件的大小与 SHA-256。包中有场景、glTF 与二进制数据、28 份材质、60 张贴图、Gemini 摄影棚和 WhiteStudio02 环境贴图，共 93 项。所有文件完整时无需联网。缺失、内容变化或只有 Git LFS 指针时，脚本优先读取 `.cache/asset-releases/` 下已验证的 ZIP，否则下载约 105.5 MiB。下载或校验失败会使构建失败。脚本在写入前核验待恢复的文件，将被替换的本地版本备份到 `.cache/asset-releases/backup-*/`，并保留其余文件。

### 由 VividRP 源工程重新生成

开发自定义材质或重新导入时，将 CMake 选项 `METALLIC_INITIALIZE_ASSETS_ON_BUILD` 设为 `OFF` 可避免下一次构建恢复发行版。手动调用初始化脚本或 `MetallicInitializeAssets` 仍可恢复。

`ImportLisbeth.py` 读取 Unity 文本序列化的 `Lisbeth_GFL2_LookDev.prefab`，通过 `.meta` 的 GUID 找到启用的静态网格、材质和贴图。请从 Metallic 根目录执行，Python 需要 NumPy、Pillow、PyYAML 和 SciPy。脚本只读取 VividRP，会覆盖本地 `LocalCharacters/LisbethGF2/` 下的同名生成文件和旁边的场景清单。导入和拍摄均不会自动上传文件。

```powershell
python -B Tools/ToonCharacter/ImportLisbeth.py E:/VividRP_Reborn/Assets/lookdev/LisbethLookDev
if ($LASTEXITCODE) { throw "Lisbeth import failed" }
$scene = "Asset/LookDev/GroomShowcase/LocalCharacters/LisbethGF2.metallic_scene.json"
foreach ($profile in "metallic-toon", "gf2-hero") {
    python -B Tools/ToonCharacter/ValidateToonCharacter.py $scene --profile $profile --fail-on-warn
    if ($LASTEXITCODE) { throw "$profile failed" }
}
python -B -m unittest Tools.ToonCharacter.TestImportLisbeth Tools.ToonCharacter.TestValidateToonCharacter
```

制作后续版本时，先通过角色检查和下方 LookDev 验证，再用新标签和新目录打包，例如 `python -B Tools/ToonCharacter/PackageLisbeth.py --tag lisbeth-gf2-v2 --output .cache/lisbeth-gf2-v2`。该命令只打包场景引用的运行资产。将输出的 ZIP 和清单作为同一 GitHub Release 的附件发布，核实远端摘要后用新清单更新仓库中的 `Tools/ToonCharacter/LisbethGF2.release.json`。保留旧版本的附件供旧工作区使用。

### 查看器与 LookDev 验证

用包含 `GF2Toon` 的版本运行角色查看器，选择 `lisbethgf2`。此预制体的姿态保存在顶点中，没有动画骨架。场景共用 Gemini 的摄影棚和 WhiteStudio02 环境。导出的 glTF 默认使用半身相机，另有全身、脸部和背面相机。查看器主光照度为 1.65，LookDev 用例将初始照度固定为 3.2。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --character lisbethgf2 --pose bind
```

用 [LisbethGF2.lookdev.json](LisbethGF2.lookdev.json) 在支持 DLSS 的机器上复拍。每次给 `--output` 指定新目录。静帧 0 和 28 是全身正背面，56 是半身，84 是侧光特写，112 和 140 是左右侧光，168 是逆光，196 和 224 在同一机位关闭和打开描边，252 和 280 检查衣物透明度和眼睛。

```powershell
$bundle = ".cache/Lisbeth-" + (Get-Date -Format yyyyMMdd-HHmmss)
python -B Tools/MetallicAgent.py run Tools/ToonCharacter/LisbethGF2.lookdev.json --executable build-relwithdebinfo/Source/LookDev.exe --output $bundle --timeout 900
if ($LASTEXITCODE) { throw "Lisbeth capture failed" }
python -B Tools/MetallicAgent.py verify $bundle
python -B Tools/MetallicAgent.py export $bundle --frame 56 --resource final --output "$bundle/Portrait.png"
```

### 材质与渲染范围

[GF2Toon.materialdef](../../Asset/Materials/GF2Toon.materialdef) 使用单层 Slab 闭包。参数 0–3 控制颜色，4–8 控制 Ramp、PBR、高光和环境光，9–15 根据角色部位存放脸部、头发、眼部或布料参数。部位由场景材质覆盖的 `toonSurfaceMask` 指定。主光对应太阳槽位 0。次级光源使用包裹漫反射与 GGX。通用描边、刘海投影和透眉沿用 Metallic 的角色合成流程。

移植参考位于 VividRP 的 `Shaders/Core/Public/Toon` 和 `Shaders/Material/Toon`。[GF2Toon.slang](../../Shaders/Modules/GF2Toon.slang) 实现光照计算，[GF2ToonSurface.slang](../../Shaders/Modules/GF2ToonSurface.slang) 负责采样原材质资源并生成主光照明和投影下的响应。

| 参考源码 | 对应功能 |
| --- | --- |
| VividToonLighting.hlsl、VividToonLitForward.hlsl | Ramp 分段、GGX、Charlie 光泽、丝绸条带高光和毛边散射 |
| VividToonBangShadow.hlsl、VividToonSkinForward.hlsl | 双半球脸部阴影、俯仰修正和贴图控制的脸部高光 |
| VividToonHairCore.hlsl、ToonEye.shader | 发束双瓣高光、虹膜折射、瞳孔视差和眼神光 |
| VividToonStocking.hlsl | 当前预制体使用的无闪点透明织物、视角透光率和双瓣光泽 |

对于 ToonLit，槽 15 的前三个分量分别保存材质类型（0 布料、1 金属、2 丝绸、3 袜料）、毛边逆光强度和 MatCap 菲涅耳指数。袜料的基础 Alpha 只烘焙贴图曲线，OIT 着色时再按视角计算 Beer–Lambert 透光率。织纹用射线锥估算像素覆盖范围。OIT 超出保留层数的尾部只使用贴图覆盖率。

| 资源 | 用途 |
| --- | --- |
| baseColor / normal / metallicRoughness | 颜色、法线和按原材质范围重排的 ORM，透明衣料的 Alpha 曲线按材质烘焙 |
| customTexture0 / 3 | 脸部双半球 SDF 与全向辅助图，头发仅使用 3 存放高光贴图 |
| customTexture1 | sRGB Ramp 图集，参数 4 的 w 为 Unity 行中心，0 使用解析分段 |
| customTexture2 | UV0 到 UV1 的线性 RGBA8 查找表，RG 为高字节，BA 为低字节 |
| customTexture4 | 面部皮肤遮罩或虹膜的 EyesPlus 叠加图 |
| customTexture5 | 宝石的 sRGB MatCap |

当前验证目标是实时可见性缓冲。glTF 同时保留两套 UV。当前命中数据只提供 UV0，查找表在 UV0 重叠处存在近似。EyesPlus 与虹膜共享一次表面着色，导入时检查两者 UV 的仿射关系。披风毛边的实心和半透明区域合并为一层 OIT，薄纱使用各自的透明度曲线。更换预制体或贴图后需要重新导入。

## 6. 重建 GeminiToon 展示模型

在仓库根目录运行。Python 环境需要 NumPy、Pillow，回归测试还需要 SciPy。`--blender` 指向本机 Blender 可执行文件。

```powershell
python -B Tools/ToonCharacter/OptimizeGeminiToon.py --blender "C:/path/to/blender.exe"
if ($LASTEXITCODE) { throw "GeminiToon export failed" }
foreach ($part in "Face", "Hair", "Main") {
    python -B Tools/ToonCharacter/ValidateToonCharacter.py "Asset/Characters/Gemini/Toon/GeminiToonOptimized_$part.glb" --profile part
    if ($LASTEXITCODE) { throw "$part failed" }
}
$scene = "Asset/LookDev/GroomShowcase/LocalCharacters/GeminiToon.metallic_scene.json"
foreach ($profile in "metallic-toon", "gf2-hero") {
    python -B Tools/ToonCharacter/ValidateToonCharacter.py $scene --profile $profile --fail-on-warn
    if ($LASTEXITCODE) { throw "$profile failed" }
}
python -B tests/tools/TestGeminiCharacter.py
```

构建器读取 `GeminiToonBase.gltf`、`GeminiToonFace.glb`、`GeminiToonHair.glb`，从 `GeminiFullBody` 和 `GeminiToonFit` 的原始 rig 取得蒙皮区间。它会覆盖 GeminiToon 的三份优化 GLB、配套蒙皮、场景与 rig。调整外观时编辑 `Toon/Materials` 下的专属实例，共用的原始服装资源保持不变。

`GeminiToonGeometry.py` 依赖原始网格的环线、分片顺序和 UV。更换源模型后需要复查这些对应关系，尤其是腿部与丝袜的共享三角形、腿环与裙摆的金边、前褶和尾饰的蒙皮。`Main` 包含素体、整套服装及隐藏的兼容网格，单件检查会提示超出 45,000 面的推荐值。整装预算按场景里实际启用的网格计算。Gemini 回归测试另行核对外置 `.mcskin.bin` 权重、步态接地，以及抬腿时袜面与腿环、裙摆的间隙。
