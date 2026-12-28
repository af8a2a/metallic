# Metallic / GF2 风格化角色制作、精修与视觉迭代参考手册

本手册为 [SKILL.md](../SKILL.md) 的按需展开参考，结合《少女前线2：追放》（GF2）Lisbeth LOD0 实测基准与 Metallic 引擎的 `ToonFaceComposite` / `VisibilityBufferToonOverlayShade` / `OpenPBR` 渲染契约，给出分步制作与视觉验收规范。

---

## 1. GF2 实测工艺基准 × Metallic 渲染边界对照

| 维度 | GF2 LOD0 实测基准（Lisbeth） | Metallic 引擎关键约束 |
| --- | --- | --- |
| **物理尺度** | 净高（含跟）`1.61m`，含帽 `1.67m`，头高 `0.155m × 0.149m`（7.5~8 头身），脚底 `minY ≈ 0.000m` | 严格 1 单位 = 1 米、Apply Scale `(1,1,1)`，避免 Meshlet 位置量化与蒙皮异常 |
| **焦点面数分配** | 总面 `113.6k`：主服装 `51.8k`（46%）、身体 `15.7k`（14%）、头发 `13.8k`（12%）、立体编绳 `12.4k`（11%）、毛领卡片 `10.6k`（9%）、脸+五官 `4.2k`（4%） | 实时硬上限 `300k`（Hero 推荐 `40k~130k`）；边长重点投向脸 `4.0~4.6mm`、微件 `3.2~3.5mm`、睫毛 `2.3mm`，严控 `<0.5mm` 微三角（`<= 15%`） |
| **眼部多层 & 刘海深度窗** | `EyeWhite` → `Eyes` 虹膜 → `EyesPlus` 高光 → `EyeShadow` 投影 → `Lashes` 立体睫毛 → `Brows` 眉毛（层间 `1~6mm` 偏置） | `VisibilityBufferToonOverlayShade.slang` 硬限：**`EyeLiner <= 40mm`**（`minFacingCos = 0.50`）、**`Eyebrow/Eyelash <= 48mm`**；内层刘海须紧贴额头控制在 `10~36mm` 内 |
| **8-bit `toonSurfaceMask`** | 对应实机不同 Shader/Pass 与描边开关 | `bits[2:0]`: `0=Cloth, 1=FaceSkin, 2=BodySkin, 3=EyeLiner, 4=Eyebrow, 5=Eyelash, 6=HairBangs, 7=HairMain`；`bit3=8 (Stylized)`；`bits[7:4]=OutlineGroup(0..15)`，眼眉睫保持 `0` |
| **贴图分级与 ORM 通道** | 主服/头发/毛领 `2048²`；脸/体/丝袜/帽徽/武器 `1024²`；蕾丝 `512²`；编绳/宝石/指甲 `256²`；钻石折射 `128²` | 全 2 次幂尺寸；glTF 2.0 ORM 约定 **`R=AO, G=Roughness, B=Metallic`**（裸肤 `B=0`）；Face SDF 绑至 `ToonHeadSkin.material` 的 `customTexture0` |
| **切线帧与蒙皮** | 显式法线+切线，单顶点最多 4 骨权重 | glTF 导出必带 `VEC4 TANGENT`（Mikktspace）保 Meshlet 切线帧一致；骨骼含 `Head` 骨（支撑 `ToonFaceComposite` 头部正交刘海投影与 Eye Optics） |

---

## 2. AI 建模 + DCC 精修推荐流水线（适配 Metallic）

1. **三视图与部件清单锁定**：准备中性平光 A-Pose 正/侧/背三视图与部件清单（明确每个部件对应的 `toonSurfaceMask`、`doubleSided`、`alphaMode`、实体微件或卡片策略）。
2. **母体复用 + 分件 AI 生成**：
   - 复用米制标准素体、头部五官与 `*.mcchar.json` / Ozz 骨架母体；
   - 头发、上衣、裙摆、袖子、靴子、披风、武器独立生成高模参考，逐件跑 `ValidateToonCharacter.py <part.glb> --profile part` 排除缩放与拓扑故障。
3. **Blender / Python 确定性精修**：
   - 定向重拓扑，把面数集中在面部、发束轮廓、扣件与大褶皱；
   - 用参数化微件库替换 AI 糊掉的纽扣、搭扣、编绳与宝石；
   - 抛弃 `xatlas` 碎块 UV：Face 连续正面 `UV0` + 对称 `[0,1]` `UV1`，Hair 拉直发束 `UV0/UV1`；
   - 导出带 `NORMAL` + `TANGENT (VEC4)` + `TEXCOORD_0/1` + 归一化 4 骨权重的 `.glb` / 外链 `.gltf`。
4. **语义材质与场景组装**：
   - 先做材质语义 Mask 并对 Albedo 去光影，再按绸缎/哑光布/高光皮/漆皮/金属/裸肤合成 `Normal (OpenGL +Y)` 与 `ORM (R=AO, G=Roughness, B=Metallic)`；
   - 编写独立 `Metallic.MaterialInstance`（`.material`）并在 `*.metallic_scene.json` 中为所有活跃部件准确绑定 `toonSurfaceMask` 与 `materialAsset`，用 `alphaMode=MASK + alphaCutoff=1.0 + alpha=0` 干净屏蔽被替换的底模部位。

---

## 3. Metallic LookDev 5 视角视觉评审量表

通过 `ValidateToonCharacter.py <scene.metallic_scene.json>` 达成 `0 ERROR` 后，使用 `Tools/MetallicAgent.py` + `LookDev.exe` 在统一棚拍光照下固定采集以下 5 视角（需要前后对照时配合 `Tools/CompareRenderFrames.py`）：

| 视角 | 核心验收目标 | 典型缺陷与定向回修动作 |
| --- | --- | --- |
| **1. 正面全身（标准主光）** | 头身比例、剪影层次、皮肤/绸缎/哑光布/高光皮/漆皮/金属分区质感 | 皮革发粉无光泽 → 拆出独立皮革 `.material` 压低 `Roughness` 并去除织物绒感；皮肤暗沉发灰 → 检查 Albedo 去光影与 ORM.B 是否误含金属度 |
| **2. 背面全身** | 后发层次、披风内外衬分离、裙摆内侧双面、靴跟接缝 | 裙底或披风内侧透空 → 拆出薄片子部件在 `.material` 设 `doubleSided: true`；后发结块 → 拆细条带发束并丰富层次 |
| **3. 脸部 3/4 侧光特写** | `FaceSDF` 平滑明暗、RayQuery3D / OrthoHairSM 刘海投影、刘海透视眼眉睫 | 刘海遮挡处眼眉睫突然消失 → 检查 `HairBangs -> Eye/Brow/Lash` 深度差是否超过 `40mm / 48mm`；侧脸眼球漏透 → 确认 `EyeLiner` 前向法线与 `minFacingCos=0.50` 贴合；脸部无刘海投影 → 核查刘海 `toonSurfaceMask` 的 class 是否为 `6 (HairBangs)` |
| **4. 强逆光 / 侧逆光** | 发丝高光连续性、毛领/蕾丝边缘透明度、轮廓光质感 | 头发高光碎裂 → 重做拉直发束 `UV0/UV1` 与 Mikktspace `TANGENT`；毛领黑边锯齿 → 补齐毛片根暗尖亮 AO 与干净 Alpha 羽化 |
| **5. 描边 / 拓扑核查** | 描边分组边界干净、眼周零脏线、无硬边裂缝或非流形黑斑 | 眼眉睫出现粗黑边 → 核查 `EyeLiner/Eyebrow/Eyelash` 的 `toonSurfaceMask` 高 4 位 `outlineGroupId == 0`；局部接缝黑斑 → 回 DCC 修复非流形边与重导出 `TANGENT` |

---

## 4. 闭环返工铁律

- **硬门禁优先**：脚本报 `ERROR` 时绝不靠修改 LookDev 灯光/曝光参数绕过。
- **单变量局部迭代**：每轮只修定位到的 1~2 个部件或材质，修完重跑 `ValidateToonCharacter.py` 确认 0 回归，再用 `MetallicAgent.py` + `CompareRenderFrames.py` 做同机位像素对比验证改善。
