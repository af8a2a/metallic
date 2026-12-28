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

## 5. 重建 GeminiToon 展示模型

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
