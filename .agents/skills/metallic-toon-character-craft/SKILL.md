---
name: metallic-toon-character-craft
description: 在 Metallic 引擎（GPU-Driven VisibilityBuffer + MeshletStream + Slang + OpenPBR + ToonFaceComposite）中按《少女前线2：追放》（GF2）次世代风格化 PBR+Toon 品质标准制作、拆分、精修与验收二次元角色及武器模型。优先执行确定性规则脚本 `Tools/ToonCharacter/ValidateToonCharacter.py` 强约束物理尺度、面数预算、8-bit `toonSurfaceMask` 语义拆分、`40mm/48mm` 刘海透视深度窗、UV0/UV1/Mikktspace Tangent、法线、顶点色、蒙皮与 ORM/贴图边界；再用本 Skill 的工艺规则指导脚本无法判定的造型比例、母体复用与分件策略、微几何取舍、去光影材质分层及 `MetallicAgent.py` 多视角闭环迭代。用于 AI 3D 角色生成后精修、外部角色/glTF 接入 Metallic Toon LookDev 与迭代验收；不用于通用场景资产、底层 RHI/Shader 开发或性能剖析。
---

# Metallic / GF2 风格化角色制作与验收工作流

核心原则：**凡是能用确定性规则量化的边界，一律由脚本拦截（`0 ERROR` 为硬门禁）；本 Skill 只承载脚本无法判定的造型、工艺取舍与闭环迭代决策。**

- 规则检查器 CLI 契约、`toonSurfaceMask` 位定义与规则清单见 SSOT：[Tools/ToonCharacter/README.md](../../../Tools/ToonCharacter/README.md)
- 引擎侧语义掩码与透视深度窗源码契约：[ToonFaceCompositeParameters.h](../../../Source/Runtime/Render/Core/ToonFaceCompositeParameters.h) · [VisibilityBufferToonOverlayShade.slang](../../../Shaders/Features/VisibilityBuffer/VisibilityBufferToonOverlayShade.slang)
- LookDev 离线录制、诊断与帧对比管线见：[Documentation/AgentDebug.md](../../../Documentation/AgentDebug.md)
- GF2 量化参考、AI/DCC 分件精修流程与 5 视角视觉评审量表见：[ModelingAndIterationGuide.md](./references/ModelingAndIterationGuide.md)

---

## 1. 硬门禁优先：脚本检查命令

每次模型导出、精修、构建外链 `.gltf` 或修改 `*.metallic_scene.json` 后，**必须先跑检查脚本**；存在任何 `ERROR` 时**禁止**在 LookDev 中强拉灯光或材质参数掩盖资产缺陷，必须先按 `findings[].fix` 回 DCC/构建脚本修完再重跑。

```powershell
# A. 检查完整 Metallic 风格化场景清单（解析多源 glTF/GLB、.material、toonSurfaceMask 与 40mm/48mm 深度窗）
python -B Tools/ToonCharacter/ValidateToonCharacter.py Asset/LookDev/GroomShowcase/LocalCharacters/<Char>.metallic_scene.json --profile metallic-toon

# B. 检查 DCC / AI 导出的整人 .glb / .gltf / .obj
python -B Tools/ToonCharacter/ValidateToonCharacter.py <path_to_character.glb> --profile gf2-hero --json

# C. 检查单个正在迭代的 AI 模块化部件（头发 / 上衣 / 靴子 / 武器）
python -B Tools/ToonCharacter/ValidateToonCharacter.py <path_to_part.glb> --profile part
```

- 最终合入前用 `--fail-on-warn` 逐条审阅 `WARNING`，确认每条告警均为明确接受的艺术/LookDev 例外而非疏漏。

---

## 2. 脚本无法约束的 5 条核心制作工艺（提示词强规范）

### 2.1 禁止“整人一坨生成”：坚持「标准化母体 + 分件组装」
- **头部与素体复用标准化母体**：优先基于已验证的米制 A-Pose 素体、骨骼（含 `Head` 骨，兼容 `*.mcchar.json` + Ozz）与多层面部五官母体迭代脸型和妆容，不要让端到端 3D AI 从零生成带眼眶和嘴腔的脸部拓扑。
- **外装与道具分件生成并按语义拆分**：按 `HairBangs`、`HairMain`、`Top`、`OuterSkirt`/`InnerSkirt`、`Sleeve`、`Boots`、`Cape`、`Weapon` 分件制作；同一套服装上不同物理光学属性的部件（白色绸缎、哑光布、高光皮革、漆皮高跟、金属扣）必须拆成独立 Primitive / `.material` 并分别配置 `doubleSided`、`toonSurfaceMask` 与描边分组（bits `7:4`）。
- **善用 Metallic 外链 `.gltf` 变体工作流**：参考 `Tools/BuildGeminiToonBase.py` 方式，局部精修或替换子部件时优先产出增量 `.bin` + 外链 `.gltf` 与独立 `.material`，避免无谓复制几十 MB 的基础蒙皮缓冲区。

### 2.2 实体微几何 vs 贴图表达的工艺裁决
- **必须做真 3D 实体（`3~4mm` 边长精度）**：纽扣、搭扣、螺旋编绳、胸口多面宝石、衣领与裙摆折边厚度、独立鞋跟、立体卷翘睫毛与独立眉毛。优先由程序化脚本从微件库沿服装边缘曲线排布，而不是让 AI 雕塑硬糊。
- **低面插片 / 高频平铺条带**：毛领/兽耳绒毛采用放射状错层低面毛片（约 `15~25` 面/片）+ 顶点色根部 AO（或 Metallic Groom `*.mgrm` 发丝方案）；蕾丝花边采用极简窄条带 + 高频平铺 `UV0` + `512²` 无缝贴图，不挤占主装 `2048²` 图集。
- **交给 PBR Normal + ORM 表达**：织物细纹、皮革颗粒、车缝线压痕、金属拉丝。

### 2.3 按部位差异化的法线、深度窗与顶点色“美术意图”
- **法线策略**：`BodySkin`、`Cloth`、`Weapon` 严守写实几何法线 + 显式 Mikktspace `VEC4 TANGENT`（保证 Metallic Meshlet 切线帧与 OpenPBR 高光精确）；仅 `FaceSkin` 做局部平滑法线修型并配套 Linear `Face SDF`（绑定到 `ToonHeadSkin.material` 的 `resources.customTexture0`）。
- **严格贴合 Metallic 透视深度窗**：`VisibilityBufferToonOverlayShade.slang` 对被刘海遮挡的透视五官强制校验前向深度差（`EyeLiner <= 40mm` 且 `facingCos >= 0.50`、`Eyebrow / Eyelash <= 48mm`）。造型设计时，内层刘海紧贴额头并距眼球保持 `10~36mm`，眉毛/睫毛浮于眼白前方 `2~6mm`，避免过厚浮空刘海导致透视五官被截断或侧脸穿帮。
- **发片与描边分组**：头发采用有截面厚度的条带发束（每束 `60~120` 面），拉直 `UV0/UV1` 保连续高光；在 `*.metallic_scene.json` 中为 `EyeLiner(11)`、`Eyebrow(12)`、`Eyelash(13)` 与薄蕾丝保持 `outlineGroupId = 0`，避免眼周黑糊；若写入 `COLOR_0`，按“鼻翼/嘴角/发梢归 `0`，外轮廓 `0.6~1.0`”梯度分布。

### 2.4 去光影（De-lighting）、ACEScg 色域与语义分区材质
- **纯净 Albedo**：主色图只画中性无阴影固有色，严禁烤死 AI 阴影黑斑或假高光；在 Metallic ACEScg 工作色域下，暗面压暗统一交给实时光照、RayQuery/OrthoHairSM 刘海投影、ORM.R（AO）与材质阴影色偏控制。
- **先语义分割，再合成 glTF 2.0 ORM**：注意 Metallic / glTF 2.0 标准通道为 **`R = AO`、`G = Roughness`、`B = Metallic`**（裸肤 `B` 通道必须清零，禁止误将高金属度烤进皮肤）。先按绸缎/哑光布/高光皮/漆皮/金属/裸肤/丝袜划分语义 Mask，再映射合理粗糙度与 IOR。

### 2.5 数据门禁 + `MetallicAgent.py` 多视角双闭环迭代
每轮迭代严格按以下顺序推进，单轮只改被定位的部件或材质：
1. **部件级门禁**：新生成/精修部件先跑 `ValidateToonCharacter.py <part.glb> --profile part` 清零尺度、退化面、法线、Tangent 与 UV 问题。
2. **整人装配级门禁**：挂入 `*.metallic_scene.json` 后跑 `ValidateToonCharacter.py <scene.metallic_scene.json> --profile metallic-toon`（或 `gf2-hero`），确保 `0 ERROR`、8-bit `toonSurfaceMask` 完备且刘海透视深度窗达标。
3. **LookDev 实机视觉终审**：通过 `Tools/MetallicAgent.py` 驱动 `LookDev.exe`（详见 [Documentation/AgentDebug.md](../../../Documentation/AgentDebug.md)）固定 5 视角采集无损帧（正面全身 / 背面 / 3/4 侧光脸特写 / 强逆光毛发与轮廓 / 描边与线框核查），并配合 `Tools/CompareRenderFrames.py` 做迭代前后 A/B 对比，按 [ModelingAndIterationGuide.md](./references/ModelingAndIterationGuide.md) 视觉缺陷清单定向回修。

---

## 3. 仓库安全与交付约束

- 修改 `Tools/`、`Shaders/` 或 `Source/` 后，务必运行 `python -B Tools/RunCIStaticAudits.py --changed` 验证通过 Metallic 全部静态审计；遵守 `AGENTS.md` 中的工作区整洁要求，生成的诊断截图、视频和 `.cache/` 证据不得提交进源码库。
- 每次迭代交付时必须同时报告：**规则脚本结果（status / score / 0 ERROR 确认）**、**修改的模型/材质/场景清单**，以及 **5 视角 LookDev 视觉检查中已验证项与未验证项**。
