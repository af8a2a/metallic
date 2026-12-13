# Gemini · Walk

Gemini 是随 Metallic 分发的全身蒙皮角色（二进制网格、发丝与贴图资产通过 **Git LFS** 托管，克隆仓库后请确保已运行 `git lfs pull`）。打开 [Gemini.glb](Gemini.glb) 可以直接预览模型和行走动画。要在 Metallic 中查看发丝、皮肤散射、眼睛反射和脚底接触，请使用 [GeminiWalk 预设](GeminiWalk.lookdev_preset.json)。

## 在 Metallic 中播放

在已配置的编辑器构建目录中单独构建 `HighQualityCharacter` 目标。切换到仓库根目录，将下方的程序名替换为该构建输出的可执行文件路径。

```powershell
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiWalk.lookdev_preset.json
```

（也支持 `--realtime` 快速预览模式。）

预设会选择全身相机、应用紫色染发参数并循环播放 `GeminiWalk`。在 **Character Rig** 中可以暂停和拖动时间。只选场景会使用编辑器默认的姿势和发色。首次运行时引擎会在本地生成网格和 Ozz 缓存。

For standalone playback, load `Gemini.glb` and select `GeminiWalk`. The GLB embeds the PBR textures, the rig and the animation. Run the command above from the repository root with the optional `HighQualityCharacter` executable to see the 4-layer native MGRM v2 strands (coreless hair waves, fringe, 3D eyebrows, 3D eyelashes), 19 OpenPBR.Value materials (eyes, velvet, anisotropic silk, cutout filigree lace, 28D thinFabric stockings, feathered snowy inner-ear fluff, brushed gold, faceted gems, calfskin leather, split 2K head/body skin), high-detail sculpted garment pleats/eyelets/interlaced laces/buckles/bows/gloves, studio and camera. No external character installation is required.

## 动画与坐标

| 项目 | 约定 |
| --- | --- |
| 坐标系 | 米，Y 向上，角色面朝 +Z，鞋底接触面为 Y = 0 |
| 角色 | 25 个蒙皮网格（366,049 顶点 / 556,746 三角面），78 个关节，每顶点最多 4 个权重 |
| 循环 | 60 Hz，68 个间隔，约 1.133 秒。第 0 帧左脚触地，第 34 帧右脚触地，第 68 帧与第 0 帧重合 |
| 移动 | 原地行走。接入移动控制器时，沿角色前方每循环移动 1.065 米，正常播放速度下约 0.94 米/秒 |

导出连续帧时只取 0–67 帧。根骨保持原位，重心起伏和横移写在 COM 上。手指、裙摆、后裙片、卷尾和长发体积网格都使用这套骨架。步态已经包含足跟落地、脚掌滚动和脚尖离地，预设关闭了额外的腿部 IK、锁脚和附加呼吸。当前提供一套固定服装和一个循环，未制作表情、身材滑块或 SMP 服装模拟数据。

## 资产布局

- [场景](../../LookDev/GroomShowcase/LocalCharacters/GeminiFullBody.metallic_scene.json) 和 [绑定清单](../../LookDev/GroomShowcase/LocalCharacters/GeminiFullBody.mcrig.json) 放在角色浏览器的发现目录。场景先载入 `main` 角色，再载入 `studio` 展台。[Studio.glb](Studio.glb) 可以独立替换。
- [骨架](Gemini.mcchar.json) 和 `Gemini.mcskin.bin` 保存与 GLB 对应的逆绑定矩阵、关节索引和权重。[行走片段](Animations/GeminiWalk.mcanim.json) 对应的 `.mcanim.bin` 使用 73 条相对静止姿势的轨道。修改网格顶点顺序或骨架后需要同步更新这些数据。
- `Gemini_Head` 沿用 VividRP 优化版脸部的轮廓和 UV。面部经过细分，后脑和颈部连接到身体蒙皮。独立的零穿模扁球眼球与眼睑内缘跟随头骨，眼球 UV 中的星形瞳孔与 Metallic 的眼部光学参数及 `GeminiEye` 双层角膜清漆材质对齐。猫耳（`Gemini_Ears` + `Gemini_EarFluff`）移除低模硬边锥体，升级为 3,570 根雪白渐变羽状内耳绒毛与 1,400 根淡紫耳缘/猞猁耳尖绒丝。
- 4 层 MGRM v2 原生 3D Groom（共计 42,358 根发丝、1,119,534 段，统一绑定至 `Gemini_Head` 以确保零回读 GPU 头皮骨骼桥接无缝跟随行走动画）：[长发波浪](Groom/Gemini.strands.json)（21,040 根渲染发丝 + 354 根模拟导线）、[无实心管芯刘海](Groom/Fringe.strands.json)（17,698 根）、[3D 眉毛](Groom/GeminiEyebrows.strands.json)（2,300 根）与 [3D 睫毛](Groom/GeminiEyelashes.strands.json)（1,320 根）。头发去除了实体塑料管芯，仅保留贴合头皮的极薄哑光底帽。
- 全套 19 项 `OpenPBR.Value` v2 材质覆写（8 套自定义 `.materialdef` + 仓库 `BisquePortraitSkin.materialdef`）：拆分独立 2K [面部皮肤](Materials/HeadSkin.material) 与 2K [全身皮肤](Materials/BodySkin.material)（含白丝下方的完整腿部皮肤）、[双层角膜眼球](Materials/Eye.material)、[丝绒绒毛（fuzz）](Materials/Velour.material)、[内耳羽绒](Materials/EarFluff.material)、[各向异性丝绸](Materials/Satin.material)、[真 `alphaMode: mask` 镂空蕾丝](Materials/Lace.material)、[28D 物理 `thinFabric` 半透白丝](Materials/Stockings.material)、[拉丝镀金](Materials/Gilt.material)、[切面紫晶/珍珠](Materials/Iolite.material) 与 [小牛皮靴](Materials/Boot.material)，并离线烘焙了全场景 25 网格 AO 与 45 张运行时贴图。服装包含高密胸衣鱼骨/刀褶裙摆/褶皱泡泡袖、真实中空 3D 金属气眼与上下交织鞋带/胸衣绑带、靴筒滚轮针扣与挂脖鎏金搭扣、扣环链条、高定捏褶燕尾蝴蝶结以及法式手套指向线与星晶指环。发丝复用 [RTXCR Chiang 定义](../../Materials/RTXCRChiang.materialdef)，灯光使用 [White Studio 02](../../LookDev/WhiteStudio02/white_studio_02_4k.exr)。

从仓库根目录运行以下检查，依赖见 [requirements-cpu.txt](../../../requirements-cpu.txt)。检查覆盖场景引用、GLB 与原生蒙皮和动画的一致性、眼缘位置、肩颈接缝、足底轨迹及发根绑定。足底测试每个关键帧间隔采样四次，以 CPU 计算的 glTF 姿势评估接触误差。

```powershell
python -B tests/tools/TestGeminiCharacter.py -v
```

## 来源与许可

- **VividRP** 的 `Assets/lookdev/GeminiToon/Optimized/` 下的优化版网格和贴图经项目方授权随 Metallic 分发。角色以 `gemini_optimized.fbx` 为参考，脸部和猫耳使用 LookDev 场景中的 `Meshes/Gemini_Face_UV7.asset` 和 `Meshes/Gemini_CatEars_UV7.asset`，刘海参照 `Meshes/Gemini_Hair_Bangs_GFL2_UV7.asset` 的分束重建。面部、虹膜、耳部和服装贴图分别来自 `T_Gemini_FaceEye_Albedo`、`T_Gemini_02_IrisPupil_1K`、`T_Gemini_EarSilk_Albedo`、`T_Gemini_Outfit_Albedo` 和 `T_Gemini_TrainSilk_Albedo`。
- **MakeHuman / MPFB** 为躯干、颈部、四肢、手部和基础骨骼权重提供了 [CC0 数据](https://github.com/makehumancommunity/mpfb2/blob/0bf1118c5918b60c6f86c7ad7f05fa3cf1012613/LICENSE.md)。使用的数据包括 `src/mpfb/data/3dobjs/base.obj`、形态目标以及 `rigs/standard/` 下的 `rig.game_engine.json` 与 `weights.game_engine.json`。基础网格署名为 © 2020 Data Collection AB、Joel Palmius 和 Jonas Hauquier。身体皮肤取自 [MakeHuman System Assets CC0 包](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) 的 `young_asian_female/young_lightskinned_female_diffuse3.png` 和 `young_caucasian_female/young_lightskinned_female_diffuse.png`，重新处理了可见区域的肤色与表面细节。[CC0 全文](CC0-1.0.md) 适用于这些 MakeHuman 输入数据。
- 服装、发丝、附加骨骼、行走循环与展示场景为本样例制作。部分关节使用 Metallic 现有的 `NPC` 命名约定。播放无需第三方游戏的骨架文件、动作包或私有角色目录。
