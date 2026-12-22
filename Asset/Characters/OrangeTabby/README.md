# 橘猫与圆形博古架

在 **Material LookDev → Fur / Orange Tabby on a Bogu Shelf (Advanced)** 查看橘猫。默认机位对着右侧中层。切到 `Bogu_Round` 查看圆框，`Bogu_Joinery` 查看双抽屉和底座，`Bogu_Face`、`Bogu_Cheek` 检查眼睑与虎斑边缘。

## 安装与启动

在仓库根目录使用 Python 3.9 或更高版本。首次运行会从 [Orange Tabby v2](https://github.com/af8a2a/metallic/releases/tag/orange-tabby-v2) 获取运行包，校验 SHA-256，并将文件放到当前目录树的 `Asset/Characters/OrangeTabby` 下。已安装且校验一致的文件不会再下载。

```powershell
python Tools/FetchOrangeTabby.py
python Tools/FetchOrangeTabby.py --check
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-orange-tabby')
```

- 离线安装可先下载 [运行包](https://github.com/af8a2a/metallic/releases/download/orange-tabby-v2/orange-tabby-v2-runtime.zip)，再运行 `python Tools/FetchOrangeTabby.py --archive <本地压缩包路径>`。`--check` 离线核对八个二进制文件和配套文本是否齐全。
- 脚本只补齐缺失的文本，不覆盖本地材质、场景、用例或说明。改过 GLB、MGRM 或贴图时，先备份，再用 `--force` 恢复有差异的二进制文件。
- [完整创作包](https://github.com/af8a2a/metallic/releases/download/orange-tabby-v2/orange-tabby-v2-complete.zip) 附带 Blender 工程、Alembic、毛根数据及预览。Blender 4.5 默认打开 `03 / Bogu`，按 F12 渲染完整毛发。木作、陈设和房间可在集合 `08 / Moon gate` 中分开编辑。

## 高阶毛发展台

展台复用实时毛束渲染图。5,120 根引导线驱动 327,680 根渲染毛束，共 983,040 个线段。八个 RTXCR 材质分别控制深色虎斑至奶油色短毛。可在 `Groom` 中编辑色阶材质，用 `Fiber` 调节纤维高光、多重散射和颜色变化。默认关闭风、重力和人物头部碰撞体，使用 Mesh Shader、PPLL、深度不透明度图和时域解析。

博古架和素色棚景都是独立三维资产，放在猫之后加载。博古架的圆框、隔板、云托、双抽屉、阶梯底座、瓷器书册和房间分成七组。实时版把静态接触阴影烘入部分表面贴图。移动猫或摆件后，原位置的阴影不会跟随移动。需要自由摆放时，可用 Blender 场景重新布光。

```powershell
$lookDev = ".\build-relwithdebinfo\Source\LookDev.exe"
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.Advanced.case.json --debug-bundle .cache/OrangeTabby/Advanced
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.Studio.case.json --debug-bundle .cache/OrangeTabby/Studio
```

`Advanced` 在 1920 × 1536 下依次保存圆框、整架、坐姿全身、正脸和侧脸。对应输出为 `frames/11.ppm`、`23.ppm`、`35.ppm`、`47.ppm`、`59.ppm`。`Studio` 使用相同的高密度毛束，按正脸、侧脸、全身保存三帧。重复运行时请为每次调试指定新目录。

已有的 LookDev 如果只认识 `groom-realtime-strands`，可以使用兼容用例重现博古架的五个机位。

```powershell
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.Bogu.case.json --debug-bundle .cache/OrangeTabby/Bogu
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.BoguShell.case.json --debug-bundle .cache/OrangeTabby/BoguShell
```

`BoguShell` 使用 `shell-fur-blend-lookdev` 与轻量 World VSM，在同一套 1920 × 1536 五机位下展示博古架室内布光与毛绒轮廓投影，输出为 `frames/5.ppm`、`11.ppm`、`17.ppm`、`23.ppm`、`29.ppm`。

## 模型与毛发对比

按单张正面参考制作的折耳橘猫。头部、胸口和折耳以参考图为准，背面、四肢和环绕前爪的尾巴按坐姿补全。模型为静态姿势，未绑定骨骼。

第二版分别调整左右眼睑、内眼角和上方眉骨，更新额纹、眼下浅色带及外眼角延伸到脸颊的弧纹。GLB 底色、两档毛束和壳层贴图对应同一版生长面。重新测试时请配套更新这些文件，原有场景和用例入口保持不变。

### 选择入口

| 文件 | 用途 |
| --- | --- |
| `OrangeTabby.glb` | 单独查看底模。内嵌 4K 底色、2K 微表面法线、虹膜、眼睑及鼻头贴图，也包含胡须和两台相机。 |
| `OrangeTabby.Strands.case.json` | 在 Metallic 中测试独立毛束。引用 `OrangeTabby.metallic_scene.json` 和 `Groom/Coat.strands.json`。 |
| `OrangeTabby.StrandsDense.case.json` | 查看高密度独立毛束。引用 `OrangeTabbyDense.metallic_scene.json` 和 `Groom/CoatDense.strands.json`。 |
| `OrangeTabby.Shell.case.json` | 在 Metallic 中测试 26 层透明混合壳层毛发。引用 `OrangeTabbyShell.metallic_scene.json` 和三张控制图。 |
| `OrangeTabby.BoguShell.case.json` | 在博古架室内布光与轻量 World VSM 下测试 26 层壳层毛发与毛绒轮廓投影（五机位 1920 × 1536）。引用 `OrangeTabbyBoguShell.metallic_scene.json`。 |

GLB 使用米制，Y 轴向上，含 5 个网格、555,388 个三角形。眼球、眼睑、鼻头和 38 根锥形胡须与眉须独立于生长面。Blender 高密度毛发与 Alembic 曲线另行提供，GLB 可直接用于测试其他毛发实现。

### 运行原有三组对比用例

在仓库根目录执行。将第一行改成现有构建中的 `LookDev.exe` 路径。需要仓库的 LookDev 渲染图、`Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr` 和 `Asset/Materials/RTXCRFarField.materialdef`。使用 Git LFS 的工作区须已取回实际二进制资产。

```powershell
$lookDev = ".\build-relwithdebinfo\Source\LookDev.exe"
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.Strands.case.json --debug-bundle .cache/OrangeTabby/Strands
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.StrandsDense.case.json --debug-bundle .cache/OrangeTabby/StrandsDense
& $lookDev --case Asset/Characters/OrangeTabby/OrangeTabby.Shell.case.json --debug-bundle .cache/OrangeTabby/Shell
```

三组用例共用机位、环境、灯光和 1800 × 1440 画幅。预热 3 帧后，固定步长运行 12 帧。检查各自输出的 `frames/5.ppm` 近景和 `frames/11.ppm` 全身图。重复运行时可指定新的输出目录。

请保留 `--case` 中的参数。两套 Strands 用例都关闭风、重力和人头碰撞体。Shell 读取场景里的毛发控制图，关闭默认参数覆盖、自动挂载、代理简化及自适应 LOD。两种着色路径分别调整了环境光响应，适合检查造型和覆盖率。诊断帧不用于比较性能或绝对亮度。

## 替换毛发

- 毛束场景都只绑定渲染节点 0 的 `Tabby_Coat`。保留节点顺序、三角形顺序和 UV。重拓扑后需重新生成 MGRM 的毛根绑定，改动 UV 后需重烘控制图。
- 两份 MGRM v2 共享 5,120 根引导线、8 个色阶材质和同一套着色设置，每根曲线 4 个控制点。高密度版保留常规版全部毛束、材质索引与绑定，再从离线短毛中抽取并重采样 245,760 根，重点增加折耳和胸口的覆盖。总根数增加到四倍，各局部的增幅不同。
- `Groom/Coat.mgrm` 含 81,920 根渲染毛束和 245,760 个渲染线段。高密度版 `Groom/CoatDense.mgrm` 含 327,680 根渲染毛束和 983,040 个渲染线段。
- 只测试底模时，直接加载 GLB。底色与法线中保留了贴皮短绒细节，便于检查毛根之间的露底。

| 壳层控制图 | 色彩空间 | 通道 |
| --- | --- | --- |
| `GroomTint.jpg` | sRGB | RGB 为橘色、奶油色与虎斑底色 |
| `GroomMask.png` | 线性数据 | R 为长度系数，G 为密度，B 为卷曲强度，A 为覆盖权重 |
| `GroomFlow.png` | 线性数据 | RG 为切线空间毛流方向，解码为 `rg * 2 - 1`。B 为梳理强度，A 为重力及风响应 |

三张图均为 2048 × 2048。当前着色器会在顶点位移和高度裁剪时分别使用长度系数，故 R 编码为 `sqrt(长度毫米数 × sin(毛发与切平面的夹角) / 42)`。场景中的 42 毫米是换算基准，实际毛长受贴图控制。
