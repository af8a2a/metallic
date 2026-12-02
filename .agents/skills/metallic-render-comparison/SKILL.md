---
name: metallic-render-comparison
description: 在 Metallic 中按渲染帧号采集和配对 A/B 画面，生成并排或带差异图的视频，用于检查闪烁、摩尔纹、重影、时域收敛和运动中的渲染回归。支持复用已有原帧和渲染证据。性能计时由 metallic-shader-optimization 处理。
---

# Metallic 逐帧渲染对比

## 选择证据

- 先确认目标是最终画面、某个 RenderGraph 输出，还是需要对齐同一表面点的时域数据。只需确认静态效果时，优先检查一对原始截图。
- 已有两组原帧时先核对采集记录，条件匹配即可直接编码。需要重采集时，读取当前 checkout 的仓库规则，然后按目标场景、pass 和 SDK 选择已支持的 Vulkan fixture。以当前源码和 CLI 帮助确认参数和输出契约。[AGENTS.md](../../../AGENTS.md) · [采集入口](references/capture.md)
- 性能请求走专用 runner。读回、诊断与离屏重放产生的耗时只用于解释本次采集。[Metallic Shader Optimization](../metallic-shader-optimization/SKILL.md)

## 建立可比条件

- 先写明唯一变量。固定同一场景、资产版本、相机投影与轨迹、光照、曝光、后处理、输出与内部尺寸、AA/升频和预热策略。材质对照在相同几何和光照位置分两次拍摄。在采集日志中记录所用构建、图和变体，以及有效的驻留、历史重置、随机种子和采集参数。
- 相机、动画和采样按相同的渲染帧号或固定步长推进。需要线性轨迹时用 `i / (N - 1)`，单帧用起点。每个变体从等价状态重新预热，运动序列保持相同的历史演进和 camera cut。播放 FPS 单独指定。选择能复现现象的最短序列，使用新建且被 Git 忽略的证据目录。
- GPT‑6.2 可并行查阅独立的输入、fixture 源码和已有清单。A/B Vulkan 采集串行执行；每跑完一组先读退出状态、告警、实际分辨率、帧号、输出和采集工件，再决定后续动作。保留失败日志，按具体失败原因修复后用新目录复测。符合条件的 fixture 缺失时采用参考文档中的受限离屏方案，桌面录屏不提供逐帧配对证据。[采集入口](references/capture.md)

## 编码和判读

对等长、连续且采用相同 sRGB 显示变换的 8-bit RGB/RGBA PNG，使用 [CompareRenderFrames.py](scripts/CompareRenderFrames.py)。Python 需要 Pillow，FFmpeg 需要 FFV1 和 libx264，可通过 `--ffmpeg`、PATH 或已安装的 `imageio-ffmpeg` 定位。从仓库根目录执行，按文件名实际前缀设置 `--prefix-a` 和 `--prefix-b`，默认均为 `frame-`。示例输入帧文件名为 `frame-0016.png` 等。

```powershell
python -B .agents/skills/metallic-render-comparison/scripts/CompareRenderFrames.py `
  .cache/<run>/A .cache/<run>/B --fps 32 --diff-gain 8 --output .cache/<run>/video
```

- 脚本验证帧号、尺寸、FFV1 解码 RGB 哈希和 MP4 解码帧数。查看 `comparison.json` 的配对和全黑、首尾相同标志。运动时抽查首、中、尾帧与预期轨迹，循环轨迹首尾重合时检查中间帧。采集设置和轨迹是否匹配仍以两组采集记录为准。
- `comparison.mp4` 默认从左到右显示 A、B、放大的逐通道绝对差；`--diff-gain 0` 生成双联视频。FFV1 归档保留 RGB8 数值，原始 PNG 保留 alpha，线性 HDR 和辅助缓冲保留原始读回。已有 FFV1 时保留原归档，按原始清单把待比较的 SDR RGB 帧解码为对应编号的 PNG。HDR 预览须给 A/B 应用同一个显式显示变换。
- 先用固定相机检查静止时的波动，再按需求观察运动。运动时固定屏幕像素会跨越纹理和几何边界。需要量化闪烁时，用深度、运动矢量或几何把同一表面点跨帧配准，排除轮廓和遮挡，报告 ROI、亮度域及指标。查看原帧或无损归档确认细线和微小色差，MP4 的 4:2:0 色度采样会削弱细节。
- 交付可查看的 MP4、无损源和清单链接，标明左右变体、场景与 pass、帧范围、FPS、观察以及证据边界。相同像素可支持当前对照条件下的一致性；单组画面不足以建立算法归因。
