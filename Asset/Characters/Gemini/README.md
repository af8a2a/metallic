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

## Stage 25A 服装试模

[47% 版](GeminiToonFit_47.lookdev_preset.json) 和 [52% 版](GeminiToonFit_52.lookdev_preset.json) 共用放松站姿、160 mm 全身镜头和 [Gemini Toon](GeminiToon.lookdev_preset.json) 的脸、发型与骨架。服装使用深蓝、紫色、象牙白，露出的皮肤单独使用统一肤色。腰带两侧上沿约为身高的 66%。

以鞋底为零点、普通发顶为 100%（约 1,743 mm，排除猫耳和呆毛）。百分比表示正面白裙下缘的目标高度，褶边略有起伏。两版只改变白裙和错位前片的长度，腰带、斜口宽袖、后侧长片和厚底鞋保持相同。

```powershell
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_47.lookdev_preset.json
```

在仓库根目录执行 `python -B Tools/BuildGeminiToonOutfit.py` 可从现有 Toon 资产重新生成两套试模。外衣和裙片共用原生蒙皮文件。修改裁片后，用 `python -B tests/tools/TestGeminiCharacter.py -v` 检查绑定、裙长差和厚底鞋的步行接触。

## Stage 25B 身形试模

[25B 预设](GeminiToonFit_25B.lookdev_preset.json) 沿用 25A 的 47% 裙片、骨架、步行片段与全身镜头。47% 沿用原版的裙长标记，发顶升高后没有重算裙边位置。以鞋底到普通发顶的高度除以发顶到下巴的距离，绑定姿势约从 7.49 头身变为 6.89 头身。

头部、五官、猫耳、发型和眼球定位网格一起等比放大 9.4%，颈部过渡到收窄的肩线。手掌沿腕指方向略缩短，小腿最宽处上移，鞋底保留原来的接地位置。身体皮肤使用只描线的轮廓组，面部和服装沿用 25A 材质设置。

```powershell
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25B.lookdev_preset.json
```

在仓库根目录执行 `python -B Tools/BuildGeminiToonShape.py` 可从 25A 的 47% 版重建试模。四个 glTF 文件共用 `Toon/GeminiToonShape.bin` 中的变形数据，索引、UV 和蒙皮仍引用原资产。修改 25A 的裁片后需依次运行服装、身形生成脚本，再执行上述资产测试。

## Stage 25C 后发、尾巴与腰裙

[25C 预设](GeminiToonFit_25C.lookdev_preset.json) 保留 25B 的脸、前发、身体、鞋底和相机。普通发顶至下巴的比例仍约为 6.89 头身。腰裙从原 47% 版起型，共用腰带下沿的 144 个接缝点。前片有偏心折边，象牙白底裙在两侧多一层短褶，后腰结和两条飘带给尾巴留出空间。

```text
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25C.lookdev_preset.json
```

在 25B 资产齐全时，从仓库根目录运行 `python -B Tools/BuildGeminiToonSilhouette.py`，然后运行 `python -B tests/tools/TestGeminiCharacter.py -v`。25C 独立使用 `GeminiToonFit_25C.mcrig.json`。身体视图移除原尾巴，头发视图只重排第 9 格 UV 中后颈以下的长发。新增卷发、尾巴和裙片合并在 `GeminiToonFlow.gltf`，沿用原骨架的后发、尾部和裙摆关节。两个毛发材质共用现有卡通头发材质定义。若修改 25A 裁片，依次重建 25A、25B 和 25C。

## Stage 25D 袖口、裙摆、星饰与鞋袜

[25D 预设](GeminiToonFit_25D.lookdev_preset.json) 沿用 25C 的身体、面部、头发、尾巴、相机和 47% 前摆基准。喇叭袖的外褶沿滚边翻入浅色里布。裙摆保留原腰线，前片右下角斜切，象牙白底裙在下沿加密。腰间星扣、短链、袖角与飘带末端的小星坠跟随原有骨骼，没有独立的布料或吊坠模拟。堆叠袜和踝部蝴蝶结由小腿和脚共同驱动，厚底鞋保留原来的接地轮廓。

```text
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25D.lookdev_preset.json
```

在 25C 资产齐全时，使用 NumPy 和 Pillow 从仓库根目录运行 `python -B Tools/BuildGeminiToonDress.py`，再运行 `python -B tests/tools/TestGeminiCharacter.py -v`。`GeminiToonDress.gltf` 和 `GeminiToonDress.mcskin.bin` 按材质合并服装与配饰。宝石沿用头饰的切面色表，珠光鞋底与浅紫包边共用 `DressPearl_LUT.png`。`GeminiToonDressFlow.gltf` 只引用 25C 的尾巴和后发卷束，保留它们在原蒙皮文件中的偏移量。若上游裁片变化，按 25A、25B、25C、25D 的顺序重建。

## Stage 25E 布料材质与胸饰

[25E 预设](GeminiToonFit_25E.lookdev_preset.json) 保留 25D 的脸、发型、头身比例、47% 前摆和相机。对照时可以在同一机位切回 [25D](GeminiToonFit_25D.lookdev_preset.json)。

```powershell
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25E.lookdev_preset.json
```

[ToonFabric](Toon/Materials/ToonFabric.materialdef) 在 StylizedToon 光照模型上叠加裁片明暗。[折痕图集](Toon/Textures/ToonFabric_Folds.png) 按线性数据读取，RGB 分别控制折面阴影、宽反光和断续亮边。肩带与衣身共用一套连续坐标。袖片沿环向展开，亮边随视角变化。深蓝和紫色用缎面反光，象牙白和浅紫内衬用较柔和的绒面反光。各色材质的 Fold Depth、Broad Sheen、Broken Highlights 分别控制三层强度。

`GeminiToonFabric.gltf` 直接引用 25D 的位置、法线和原蒙皮，保留顶点顺序。两枚旧胸星的三角形从索引中移除。`GeminiToonBrooch.gltf` 添加短链、银紫主星、束带星扣和菱形坠。主星跟随上身，星扣沿用束带位置的脊柱混合权重。两份 glTF 共用 `GeminiToonFabric.bin`，胸饰蒙皮单独保存在 `GeminiToonBrooch.mcskin.bin`。

已有 25D 资产时，在仓库根目录依次运行 `python -B Tools/BuildGeminiToonFabric.py` 和 `python -B tests/tools/TestGeminiCharacter.py -v`。要调整折痕与反光位置，修改生成器中的 `fold_masks()`。若上游裁片变化，先重建 25D，再核对 `CUTS` 中各裁片的顺序和列数。

## Stage 25F 袖口与后腰飘带

[25F 预设](GeminiToonFit_25F.lookdev_preset.json) 沿用 [25E](GeminiToonFit_25E.lookdev_preset.json) 的面部、头发、身体、原有胸饰、前摆和相机。后腰结翼向内翻折，短侧摆与长飘带分层展开。长带的窄滚边和四角星纹直接嵌入网格。袖角由上臂和前臂共同驱动，腕侧保留原有开口。单侧腿环按腿部截面拟合。各处星坠跟随悬挂点的骨骼权重，没有独立的摆动模拟。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25F.lookdev_preset.json --watch-assets
```

已有 25E 资源时，在仓库根目录运行 `python -B Tools/BuildGeminiToonRibbon.py`，再运行 `python -B tests/tools/TestGeminiCharacter.py -v`。保留窗口即可刷新模型。`GeminiToonRibbonBase.gltf` 复用原服装的顶点与蒙皮，只移除被替换裁片的三角形。`GeminiToonRibbon.gltf` 使用独立的原生蒙皮和 [深蓝缎面材质](Toon/Materials/RibbonSatin.material)，与底层服装共用 25E 的折痕图集。调整上游版型后，先重建 25D 和 25E，再核对生成器里的 `CUFF` 和 `REPLACED`。

## Stage 25G 肩带、菱形裁片、蕾丝与厚底鞋

[25G 预设](GeminiToonFit_25G.lookdev_preset.json) 沿用 [25F](GeminiToonFit_25F.lookdev_preset.json) 的面部、头身比例、47% 腰裙版型和相机。深蓝肩带与象牙白菱形裁片共用接缝，保留原来的领口、星扣和垂链。裙边由带 48 个镂空花孔的外层、窄包边和浅紫衬层组成，沿用裙摆骨骼权重。鞋头单独起伏，鞋底分出前掌、足弓与后跟。前掌与后跟保留原来的着地高度。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25G.lookdev_preset.json --watch-assets
```

已有 25F 资源时，运行 `python -B Tools/BuildGeminiToonCouture.py` 重建 25G，再用 `python -B tests/tools/TestGeminiCharacter.py -v` 检查蒙皮、接缝和花孔。生成器按 25D 的裁片编号合并 `REPLACED` 和 `RECUT`，由 `GeminiToonCoutureBase.gltf` 保留原顶点与蒙皮偏移。新裁片使用 `GeminiToonCouture.gltf` 和独立的 [折痕图集](Toon/Textures/Couture_Folds.png)，肩带下缘的纹理接回 25E 上衣。修改上游裁片顺序时需同步核对两份编号表。

## Stage 25H 星坠下方的斜褶裙片

[25H 预设](GeminiToonFit_25H.lookdev_preset.json) 在 [25G](GeminiToonFit_25G.lookdev_preset.json) 的象牙白裙面上加了一层斜裁裙片。宽褶从腰链下方展开，外侧的窄褶逐段抬高，斜边下接一圈短荷叶边。深蓝前摆、腰饰、原裙边的 48 个镂空花孔和 47% 裙长保持不变。新裙片沿用裙腰与下摆的骨骼权重，未增加布料模拟。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25H.lookdev_preset.json --watch-assets
```

已有 25G 资源时，运行 `python -B Tools/BuildGeminiToonPleats.py` 重建 25H，用 `python -B tests/tools/TestGeminiCharacter.py -v` 检查接缝和蒙皮。生成器从 25D 纸样的 `Ivory[15]` 取第 64 至 110 列，腰缝保留 47 个接点，腰下每个间隔细分为四段。`DARTS` 控制褶距，`REACH` 控制斜边落点。[折痕图集](Toon/Textures/Pleats_Folds.png) 的左下六格用于新裁片，右侧原裙面格绘制层间投影。两层共用图集，袖口和原有 25G 材质文件不变。

## Stage 25I 细紫边与疏密褶

[25I 预设](GeminiToonFit_25I.lookdev_preset.json) 保留 [25H](GeminiToonFit_25H.lookdev_preset.json) 的星坠、上层斜褶、前摆和 47% 裙长。下层沿用原紫色面料，包边宽度中位数从 7.91 毫米缩至 2.69 毫米。48 个镂空花孔随褶距错开，窄褶聚在一起，宽褶舒展成弧线。下沿向内折回约 0.91 毫米，内衬在部分褶谷露出。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25I.lookdev_preset.json --watch-assets
```

已有 25H 资源时，运行 `python -B Tools/BuildGeminiToonFlounce.py` 重建 25I。生成器用索引在原裙装和 25G 裁片中移除旧裙边，保留原有顶点与蒙皮数据。`BINDING` 控制包边宽度比例，`pitch` 分配花孔间距，`scallop` 控制褶尾弧度。新裁片从 144 段包边接缝过渡到 576 段裙边，使用独立的[折痕贴图](Toon/Textures/Flounce_Folds.png)。用 `python -B tests/tools/TestGeminiCharacter.py -v -k flounce` 检查换片范围、接缝权重、花孔、褶距和折边。

## Stage 25J 上衣曲面与紫色束带

[25J 预设](GeminiToonFit_25J.lookdev_preset.json) 沿用 [25I](GeminiToonFit_25I.lookdev_preset.json) 的肩带、象牙白菱形裁片、星扣和裙装。深蓝衣身从胸前接缝连续延伸至后背，袖窿向内翻边，紫色束带沿下缘收进深蓝衬里。两块面料单独使用[折痕贴图](Toon/Textures/Bodice_Folds.png)，上半区绘制深蓝衣身的收褶和短反光，下半区绘制紫色束带的弧形折光。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25J.lookdev_preset.json --watch-assets
```

已有 25I 资源时，运行 `python -B Tools/BuildGeminiToonBodice.py` 重建 25J。`neckline` 确定肩带接点和袖窿弧线，`drape` 控制胸前起伏，`waistband` 控制束带和折边。用 `python -B tests/tools/TestGeminiCharacter.py -v -k bodice` 检查换片范围、接缝、蒙皮和 UV。

## Stage 25K 立领、肩带、菱形压边与袖套

[25K 预设](GeminiToonFit_25K.lookdev_preset.json) 保留 [25J](GeminiToonFit_25J.lookdev_preset.json) 的衣身、束带、星饰和裙装。立领的三道细边直接嵌入领身，肩带外沿在接近袖窿时逐渐收薄。象牙白菱形裁片沿边缘压出窄槽，袖套则在上沿和袖箍处收褶。四个部位按这个顺序共用一张[折痕贴图](Toon/Textures/Tailoring_Folds.png)，每个部位占四分之一高度。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25K.lookdev_preset.json --watch-assets
```

已有 25J 资源时，运行 `python -B Tools/BuildGeminiToonTailoring.py` 重建 25K。主脚本生成立领、肩带和菱形裁片，调用 `Tools/BuildGeminiToonSleeve.py` 生成上臂袖套。旧裁片移除后，原 `couture` 中的 `Ivory` 和 `Lining` 已无可见面，生成器同步移除对应绘制和蒙皮条目。其他裁片仍从原来的二进制偏移读取蒙皮数据。用 `python -B tests/tools/TestGeminiCharacter.py -v -k tailoring` 检查换片范围、材质映射、接缝和蒙皮。

## Stage 25L 喇叭袖与双层折边

[25L 预设](GeminiToonFit_25L.lookdev_preset.json) 沿用 [25K](GeminiToonFit_25K.lookdev_preset.json) 的袖箍、上臂袖套和骨架。深蓝外袖向后展开，腕部的两道斜褶止于滚边上方。象牙白内衬在手背侧回折，在垂角一侧分成两个长短错开的尖端。星坠仍挂在原来的长尖端上。垂坠造型由网格和蒙皮驱动，不依赖布料模拟。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25L.lookdev_preset.json --watch-assets
```

保留 25K 资源，运行 `python -B Tools/BuildGeminiToonBell.py` 重建 25L。生成器从 `ribbon` 中移出左右喇叭袖及其星坠，将新裁片写入 `bell`。左右袖各占[折痕贴图](Toon/Textures/Bell_Folds.png)一半，四行依次对应外袖与滚边、折边、内衬和袖筒内侧。用 `python -B tests/tools/TestGeminiCharacter.py -v -k bell` 检查换片范围、接缝、蒙皮和星坠。

## Stage 25M 自然垂臂与袖摆

[25M 预设](GeminiToonFit_25M.lookdev_preset.json) 使用[单帧站姿](Animations/GeminiDrape.mcanim.json)，仅为左右锁骨、上臂、前臂和手腕写入旋转。其余骨骼保留 [25L](GeminiToonFit_25L.lookdev_preset.json) 三视图的绑定姿态。两版的默认预设有所不同，25L 打开时为 `relaxed`，25M 打开时为 `clip`。切换到 `bind` 可单独查看裁片变化。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25M.lookdev_preset.json --watch-assets
```

运行 `python -B Tools/BuildGeminiToonDrape.py` 可从 25L 重建站姿与袖摆。25M 袖口沿用 25L 的材质、拓扑和蒙皮。生成器按站姿下袖尖的双四元数混合旋转反算星坠的绑定方向。静止时星坠垂直，换用 `Animations/GeminiWalk.mcanim.bin` 播放步行时随袖摆运动。运行 `python -B tests/tools/TestGeminiCharacter.py -v -k drape` 可核对两版衣装共用的资源、站姿轨道和星坠方向。

## Stage 25N 偏重站姿

[25N 预设](GeminiToonFit_25N.lookdev_preset.json) 直接复用 25M 的场景、服装和蒙皮。新的[单帧站姿](Animations/GeminiStance.mcanim.json) 将重心移向戴腿环的右腿，右脚平放，左膝内收，左脚稍后撤并以前掌着地。骨盆侧倾 4°，第一节脊柱抵消骨盆旋转。头部与双臂随躯干一起平移，朝向沿用 25M。

```powershell
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25N.lookdev_preset.json --watch-assets
```

运行 `python -B Tools/BuildGeminiToonStance.py` 可从 25M 预设和角色骨架重建。生成器根据支撑腿长度求骨盆高度，再根据厚底鞋的前缘落点和膝盖朝向解算两条腿。运行 `python -B tests/tools/TestGeminiCharacter.py -v -k stance` 可检查上身方向和鞋底接地。姿态在生成时烘焙，不改变步行动画。

## Stage 25O 膝部轮廓与堆堆袜

[25O 预设](GeminiToonFit_25O.lookdev_preset.json) 复用 25N 的单帧姿态和蒙皮。腿部以原模型的截面中心为轴，略收膝盖与袜口上方的小腿，柔化胫骨正面的法线。独立的 `LegSkin` 材质只在身体原有的膝部 UV 区域加入暖色。白袜沿原有折边调整宽度和斜度，保留袜口、鞋口与星饰的安装位置。`GaiterIvory` 的两块褶皱贴图分别对应左右袜套，与裙衬共用原有的象牙白材质槽。

```powershell
python -B Tools/BuildGeminiToonLegs.py
python -B tests/tools/TestGeminiCharacter.py -v -k toon_legs
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25O.lookdev_preset.json --watch-assets
```

## Stage 25P 厚底鞋与踝部蝴蝶结

[25P 预设](GeminiToonFit_25P.lookdev_preset.json) 沿用 25O 的面部、站姿、蒙皮和鞋底接地点。鞋头从横带前方开始起弧，厚底沿周向展开 UV，前掌和后跟分别绘制蓝紫渐变与珠光亮带。踝部蝴蝶结的两翼、衬里和星扣一起转向，固定扣脚，错开两条垂带。袜套保留上下接缝和吊饰位置，向外撑起中段的斜褶。专用材质 `PlushIvory` 只在图集的第二行给袜褶亮面添加暖色补光，保留与它共用材质槽的裙衬原色。

```powershell
python -B Tools/BuildGeminiToonFootwear.py
python -B tests/tools/TestGeminiCharacter.py -v -k footwear_fit
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25P.lookdev_preset.json --watch-assets
```

## Stage 25Q 蝴蝶结翻边与鞋面缎带

[25Q 预设](GeminiToonFit_25Q.lookdev_preset.json) 沿用 25P 的面部、站姿、鞋底和袜套。原服装层保留金色包边、星扣和蒙皮，仅移除旧蝴蝶结布片与横带的三角形。新增的 `shoeSatin` 层把每个结翼从结心向外翻卷，缝合内衬与两侧切边，垂带单独做出厚度和燕尾形下摆。横带沿用两道金边之间的原始顶点，缎面亮带沿脚背展开，在星扣下方减弱。两个材质共用 `ShoeSatin_Folds.png`，分别控制深蓝布料与浅紫缎面的反光。

```powershell
python -B Tools/BuildGeminiToonShoeSatin.py
python -B tests/tools/TestGeminiCharacter.py -v -k shoe_satin
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25Q.lookdev_preset.json --watch-assets
```

## Stage 25R 服装明暗与手绘折光

[25R 预设](GeminiToonFit_25R.lookdev_preset.json) 复用 25Q 的模型、蒙皮、站姿、相机和灯光。深蓝上衣、袖子和腰裙共用染色，袖筒和腰间蝴蝶结在背光处增加蓝紫反光。紫缎的亮斑随布料转折断开。象牙白裁片与褶边共用暖白底色，内衬压暗一档。鞋袜、发型、肌肤和星饰保留 25Q 材质。

`PaintedFabric.materialdef` 通过一张线性遮罩读取折影、折面反光和碎高光（RGB）。`PaintTrims_Folds.png` 的 Alpha 只控制短裙尾的染色过渡，深蓝与紫色在同一条接缝处过渡到靛紫，布料仍然不透明。`PaintBell_Folds.png` 和 `PaintBodice_Folds.png` 沿用原裁片的 UV。修改配色或笔触后从仓库根目录重新生成，25Q 可作为对照。

```powershell
python -B Tools/BuildGeminiToonPaint.py
python -B tests/tools/TestGeminiCharacter.py -v -k painted_fabric
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25R.lookdev_preset.json --watch-assets
```

## Stage 25S 袖筒与腰裙的手绘折光

[25S 预设](GeminiToonFit_25S.lookdev_preset.json) 沿用 25R 的站姿、面部、剪裁和布料配色。正面画面左袖用短折聚拢腕口，右袖用较长的斜折和留暗区。腰封星饰两侧的反光错开，裙片的碎亮边沿斜裁线收束，腰链下方保留一块较完整的深蓝。

`BuildGeminiToonBrush.py` 在 25R 的折光遮罩上绘制。`BrushSleeves_Folds.png` 只处理两片深蓝袖筒，保留袖口包边和腋下接缝。`BrushWaist_Folds.png` 只改 `belt`、`yoke`、`wrap` 三块的 RGB，保留 Alpha 中的裙尾染色。两份材质仍使用 `PaintedFabric.materialdef`，背部蝴蝶结和飘带继续使用 25R 的原图。修改笔触后从仓库根目录运行以下命令。

```powershell
python -B Tools/BuildGeminiToonBrush.py
python -B tests/tools/TestGeminiCharacter.py -v -k brush
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25S.lookdev_preset.json --watch-assets
```

## Stage 25T 深蓝布料的蓝紫环境色

[25T 预设](GeminiToonFit_25T.lookdev_preset.json) 沿用 25S 的模型、蒙皮、站姿、灯光和机位。深蓝上衣、立领与肩带、袖筒、腰裙及背结飘带使用 `IndigoFabric.materialdef`。靠近头发、袖口和腰间紫缎的暗部偏紫，外侧转折与背结下沿偏蓝。紫缎、白褶边和鞋袜继续用原材质。

`customTexture0` 保留 25S 的折影、反光、碎高光与裙尾染色。每个深蓝材质额外采样一张按原裁片 UV 绘制的线性 `customTexture1`。红通道控制暗部着色量，绿通道控制从冷蓝到淡紫的色相变化，蓝通道选出断续反光的位置。掠射角增强这些局部反光，褶谷降低其强度。色相分布固定在布料上，不随场景中其他物体的位置重新计算。

用 `Tools/BuildGeminiToonIndigo.py` 调整笔触和分布，用 `IndigoFabric.materialdef` 的 `shift` 和 `edgeColor` 调整色调。腰封和腿带在不同网格上复用了同一块 UV，所以腰裙和背饰的反光遮罩分开生成。从仓库根目录执行以下命令。

```powershell
python -B Tools/BuildGeminiToonIndigo.py
python -B tests/tools/TestGeminiCharacter.py -v -k indigo
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25T.lookdev_preset.json --watch-assets
```

## Stage 25U 象牙白袖口与裙摆

[25U 预设](GeminiToonFit_25U.lookdev_preset.json) 沿用 25T 的网格、蒙皮、站姿和照明。两只喇叭袖的翻边与内衬、斜裁裙片和下摆蕾丝共用 `IvoryVeil.materialdef` 的象牙白配色，背衬单独使用偏冷的底色。深蓝布料、紫缎、上臂袖套、白色胸片和鞋袜保持原貌。

`customTexture0` 保留原有折影和亮面。线性 `customTexture1` 的红通道标记叠层下的浅紫投影，绿通道标记薄边的暖色透光，蓝通道标记折面短笔触。褶谷与遮挡区压低透光，视线掠过自由边时亮度上升。投影固定在裁片 UV 上，透光由材质近似表现，布料保持不透明。蕾丝的透空由原网格提供，亮边位置取自 25I 的花孔上下沿。

在 `Tools/BuildGeminiToonIvory.py` 调整袖口、斜裁裙片和蕾丝的笔触，在 `IvoryVeil.materialdef` 调整配色、`lavender` 和 `edgeLight`。修改默认配色后重新生成材质实例。底裙和堆堆袜共用一个绘制批次，单独复制 `Footwear_Folds.png` 并只改 `pleats` 区块，保留原有 `PlushIvory` 材质定义。

```powershell
python -B Tools/BuildGeminiToonIvory.py
python -B tests/tools/TestGeminiCharacter.py -v -k ivory
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25U.lookdev_preset.json --watch-assets
```

## Stage 25V 深蓝腰封的缎面反光

[25V 预设](GeminiToonFit_25V.lookdev_preset.json) 只替换 25U 的 `outfit / GeminiToonDress_Navy` 材质实例。腰封上片和腰链后的搭片沿用 `IndigoFabric.materialdef`，原有站姿、镜头、光照和网格保持不变。两侧星扣附近有方向不同的短褶，主星下方保留深色布面。

`Tools/BuildGeminiToonWaistSatin.py` 沿用 25U 的两张图集和 UV，仅重画 `belt` 与 `yoke` 两个区块。斜裙与腰封共用一次绘制，其他区块和原有染色通道逐字节保留。

`customTexture0` 的 RGB 记录褶谷、亮面和短笔触。拉褶与接触阴影固定在裁片 UV 上，亮面顺着褶谷展开，减弱零碎的尖锐高光。`customTexture1` 的 RGB 控制环境色强度、蓝紫偏色和边缘反光。布面沿用原有的视角响应，侧腰的亮色在接近接缝时渐隐。

```powershell
python -B Tools/BuildGeminiToonWaistSatin.py
python -B tests/tools/TestGeminiCharacter.py -v -k waist_satin
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25V.lookdev_preset.json --watch-assets
```

## Stage 25W 腰封下沿与翻边

[25W 预设](GeminiToonFit_25W.lookdev_preset.json) 沿用 25V 的镜头、灯光、面部和 `GeminiStance` 站姿。`GeminiToonWaistHemBase.gltf` 复用原服装的顶点和蒙皮数据，仅移除原搭片、紫边和白边的三组面。上腰封、星扣、腰链和斜裙都留在原来的位置。

新裁片 `waistHem` 从原腰缝的 55 个连接点向两边各延伸 3 个，接到侧裙起点。每两个相邻连接点之间用三个三角形过渡到加密的布面。下沿的 121 个采样点形成略偏左的 V 形垂尖和两侧长短不同的褶皱。紫色包边与象牙白滚边共用接缝，深蓝布料从白边向内回折。整片沿用骨盆绑定，褶皱固定在裁片上。

`Tools/BuildGeminiToonWaistHem.py` 用同一组褶皱曲线生成网格和局部明暗贴图。`WaistHem.material` 继承 25V 的深蓝缎面参数，贴图下方独立留给内翻面，避免外侧高光绕到背面。

```powershell
python -B Tools/BuildGeminiToonWaistHem.py
python -B tests/tools/TestGeminiCharacter.py -v -k waist_hem
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25W.lookdev_preset.json --watch-assets
```

## Stage 25X 深蓝斜裙与局部卷边

[25X 预设](GeminiToonFit_25X.lookdev_preset.json) 继承 25W 的面部、站姿、腰封和 47% 裙长方案。新裁片 `skirtDrape` 只替换深蓝斜裙的主片、浅紫拼片、象牙白细边和深蓝底边。原白裙、腰链和侧裙继续使用 25W 的网格与绑定。

`Tools/BuildGeminiToonSkirtDrape.py` 沿腰线保留 41 个缝点，在下沿加密至 93 个采样点。长边顺着褶皱垂向偏左的圆弧低点，短边略向上挑。内折面沿布料的局部切线回卷。拼片和滚边在接缝处共用位置与蒙皮权重，随骨盆和两侧裙骨运动。卷边是预先塑形的网格。

深蓝和浅紫两色使用相同的 `IndigoFabric` 材质定义，共用一张褶皱贴图和一张反光贴图。压暗的内折面在贴图底部单独采样。

```powershell
python -B Tools/BuildGeminiToonSkirtDrape.py
python -B tests/tools/TestGeminiCharacter.py
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25X.lookdev_preset.json --watch-assets
```

## Stage 25Y 中央裙片、侧垂带与星链

[25Y 预设](GeminiToonFit_25Y.lookdev_preset.json) 按设定图的腰裙拆分修正 25X，保留面部、站姿、上腰封、47% 裙长、白色褶裙和后腰蝴蝶结。正面看，中央深蓝裙片从两枚星扣之间垂下，象牙白细边沿两侧折向下端，浅紫拼片留在右下角。画面左侧的长垂带挂双星链，右侧短片让出白裙和斜挂的四角星。

`Tools/BuildGeminiToonTabard.py` 从 25X 派生独立的场景、绑定和预设。新层 `tabard` 取代 `waistHem` 和 `skirtDrape`，三片布沿用同一排 61 个腰封缝点。旧腰链及两侧挂件从 `outfit` 的索引中移除，中央星饰仍用原网格。垂带和末端挂件跟随裙骨，链节各自保持刚性。垂坠由网格和蒙皮塑形，没有运行时布料模拟。

```powershell
python -B Tools/BuildGeminiToonTabard.py
python -B tests/tools/TestGeminiCharacter.py
.\build-relwithdebinfo\Source\HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiToonFit_25Y.lookdev_preset.json --watch-assets
```

## 角色资源热重载

在仓库根目录启动预览。已有窗口可以在角色面板的 `LookDev Presets` 下勾选 `Watch character assets`。

```powershell
$exe = '.\build-relwithdebinfo\Source\HighQualityCharacter.exe'
$gemini = 'Asset/Characters/Gemini'
& $exe --lumen-dlss --lookdev-preset "$gemini/GeminiToonFit_25E.lookdev_preset.json" --watch-assets
```

保持窗口打开，修改材质或重跑 `python -B Tools/BuildGeminiToonFabric.py`。监听器每 250 毫秒检查一次关联文件的时间和大小，连续保存会等到一次检查间隔内没有新写入再刷新。按 `F5` 可以强制刷新，适用于导出器保留时间戳的情况。场景有未保存的编辑时暂停刷新。

- 同一场景的预设改动直接应用机位、姿势和灯光。模型、外部 glTF 缓冲、材质实例、材质定义、贴图或蒙皮文件发生变化时，编辑器后台重新加载当前角色场景，准备好 GPU 资源后切换。单独修改资源会保留当前镜头。
- 临时文件导出不完整、材质解析失败时，查看 `[CharacterWatch]` 和场景状态。修复后再保存，或按 `F5` 重试。第一次使用新的材质程序可能需要等待着色器编译。

### 一次启动连续截图

`--lookdev-session` 启动一个隐藏渲染进程，每行读入一个 JSON 对象。只需指定 `snapshot`。写入下一行前可以修改资源，渲染器会在每条请求前检查依赖。指定 `preset` 可以换机位或切换服装，`reload` 可强制刷新。以下命令在同一进程内拍摄 25D 和 25E。

```powershell
$exe = '.\build-relwithdebinfo\Source\HighQualityCharacter.exe'
$gemini = 'Asset/Characters/Gemini'
$shots = @(
    @{ snapshot = '.cache/Gemini/25D.png' }
    @{ preset = "$gemini/GeminiToonFit_25E.lookdev_preset.json"
       snapshot = '.cache/Gemini/25E.png'
       gpuStats = '.cache/Gemini/25E.stats.json' }
)
$shots | ForEach-Object { $_ | ConvertTo-Json -Compress } |
    & $exe --lumen-dlss --lookdev-preset "$gemini/GeminiToonFit_25D.lookdev_preset.json" --lookdev-session
```

脚本可持续保持标准输入打开，读取标准输出中以 `METALLIC_LOOKDEV ` 开头的回复。每条回复包含序号 `shot`、成功标记 `ok` 和错误信息 `error`。应先确认成功再使用对应的 PNG。输入结束后进程退出，任一请求失败时退出码非零。单次截图仍可使用 `--snapshot-smoke`。

用 `python -B tests/tools/TestCharacterAssetReload.py --exe build-relwithdebinfo/Source/HighQualityCharacter.exe` 运行 GPU 回归。测试只改写 `.cache` 下的临时角色副本。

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
