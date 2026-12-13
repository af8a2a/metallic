# 用 AI Agent 调试 Metallic

`LookDev` 负责渲染、录制和采集。[`Tools/MetallicAgent.py`](../Tools/MetallicAgent.py) 负责调度、校验、差分、时序分析和验收报告。正在运行的编辑器或暂停的离线用例可通过 `metallicctl` 操作。所有示例在仓库根目录用 PowerShell 运行，输出路径均需是新路径。

## 从一次渲染开始

使用已构建的 LookDev 和 Python 3.11 或更高版本。安装 [Python 依赖](../Tools/AgentDebug/requirements.txt) 后，可用下面的命令跑通最小闭环。只运行原生 `LookDev` 无需 Python。导出 EXR 另需 `OpenEXR>=3.3`。录制 MP4 或 GIF 需要 [FFmpeg](../README.md#离线录制-mp4-或-gif)。

```powershell
$exe = '.\build-relwithdebinfo\Source\LookDev.exe'
$ctl = '.\build-relwithdebinfo\Source\metallicctl.exe'
$agent = 'Tools/MetallicAgent.py'
$examples = 'Tools/AgentDebug/Examples'
python -m pip install -r Tools/AgentDebug/requirements.txt

python $agent run "$examples/Calibration.json" --executable $exe --output .cache/calibration
python $agent verify .cache/calibration
python $agent frame .cache/calibration --frame 2
python $agent report .cache/calibration --output .cache/calibration-view
```

打开 `.cache/calibration-view/index.html`。此用例在输出帧 2 暂时关闭校准图案，第 4 帧回滚。时间线、预览图、中间纹理、采集范围、相机、操作记录和 Pass 耗时都嵌在 HTML 里。可离线转交单个 HTML，程序读取同目录的 `report.json`。报告会注明预览帧数。输入场景与本机路径可能包含敏感信息，分享前请检查。

直接调用引擎时，下面两条命令分别演示边录边存证据和只重放到指定帧。可以将 `.mp4` 换成 `.gif`，也可显式传入 `--ffmpeg <路径>`。使用 `--case` 或 `--replay` 加 `--record` 且省略 `--debug-bundle` 时，证据写到成片文件名后附加 `.debug` 的新目录。

```powershell
& $exe --case "$examples/Calibration.json" --record .cache/pattern.mp4 --debug-bundle .cache/pattern
python $agent verify .cache/pattern --movie .cache/pattern.mp4
& $exe --replay .cache/pattern --until-frame 2 --debug-bundle .cache/pattern-f2
```

也可直接将 `--debug-bundle <新目录>` 加到一条使用 `--sample` 的录制命令中。原有 `--capture` 输出单张 PPM，与录制和诊断目录互斥。只录制时仍使用 [README 中的命令](../README.md#离线录制-mp4-或-gif)。

## 用例与复现边界

从 [JSON Schema](../Tools/AgentDebug/Case.schema.json) 或以下实例开始。执行 `python $agent case-schema` 可同时获得格式和示例，`python $agent capabilities` 可查询指令、参数、纹理类型和状态。引擎在运行时核对具体样例的参数、资源和 GPU 支持情况。

| 文件 | 适合验证的内容 |
| --- | --- |
| [Calibration.json](../Tools/AgentDebug/Examples/Calibration.json) | 亮度触发、帧边界事件、事务回滚、最终颜色 |
| [DeferredOrbit.json](../Tools/AgentDebug/Examples/DeferredOrbit.json) | 旋转镜头、可见性、GPU Scene、深度、运动向量、GPU 探针 |
| [CornellPath.json](../Tools/AgentDebug/Examples/CornellPath.json) | 四个指定像素的 OpenPBR 路径与采样平均值 |
| [Benchmark.json](../Tools/AgentDebug/Examples/Benchmark.json) | 分开采集渲染图 GPU、CPU 和同步离屏渲染墙钟时间 |

| v1 字段 | 语义 |
| --- | --- |
| `version`、`sample` | 必填。版本为 1，可用 `& $exe --list-samples` 枚举样例。支持的图可选择 `renderPath` 为 `deferred`、`pathtrace` 或 `comparison`。显式 `scene`、`hdri` 限受信任的本地 CLI 用例 |
| `resolution`、`frames`、`warmup`、`fps` | 宽高范围 64×64 至 7680×4320。预热默认 32 帧，输出默认 3 秒。帧号从 0 起，不含预热。`--until-frame N` 包含第 N 帧，保留原始镜头时长和整段预热，诊断模式额外保存该帧 |
| `clock`、`seed` | 默认 `fixed`，环境和自动曝光按帧率推进。`realtime` 使用运行时步长。记录时间是输出时间线。可选的 32 位无符号 `seed` 偏移已接入的路径追踪和屏幕空间阴影采样序号。其他模拟、GPU 并行执行和异步资源加载仍可能产生差异 |
| `camera`、`orbitDegrees`、`cameraKeys` | 相机支持 `eye`、`center`、`up`、`fovDegrees`、`znear`、`zfar`、`projection`、`orthoHeight`。环绕镜头和关键帧二选一。关键帧由 `frame`、`camera` 和可选 `cut` 构成，从第 0 帧严格递增。默认线性插值，`cut:true` 在目标帧切换并重置历史 |
| `settings`、`events` | 初始设置在预热前应用。输出帧先更新轨迹，再按数组顺序执行同帧事件。可用 `settings.set`、`camera.set`、`history.reset`、`transaction.begin`、`transaction.commit`、`transaction.rollback`。事务只影响内存，回滚使历史失效，持续运动的镜头按轨迹前进 |
| `saveFrames`、`trigger` | 默认 `"none"`，可改为 `"all"` 或索引数组。诊断模式为每个输出帧记录无损 RGB8 的 SHA-256 与缩略图。触发会追加前后窗口的 PPM。逐像素比较需要原图 |
| `validation`、`budgetMiB` | 设置 `true` 要求 Vulkan 同步校验和调试消息回调。通过 `validation` 命令检查错误数和丢失消息。消息按到达区间统计，不能推断所属 Pass。原生包默认上限 512 MiB，成片、分析结果、运行日志另计 |
| `mode` | 默认 `diagnostic`。使用 `benchmark` 时关闭图像回读、探针、录制、交互控制和校验，不能同时请求这些功能 |

`trigger` 接受 `meanLuma`、`lumaDelta`、`gpuMs`、`validationErrors` 和 `probe.<探针名>`。比较符为 `gt`、`ge`、`lt`、`le`。仅捕获第一次命中，`before`、`after` 各最多 1024 帧，预滚动像素上限 256 MiB。亮度是输出 RGB8 的加权均值，探针使用 `matchedCount`。未采到可用指标时为 `inconclusive`。触发自动保存最终画面，中间资源另由 `captures` 选择。

`manifest.json` 最后发布。它引用规范化的 `case.json`、初始 `settings.json`、`frames.jsonl` 哈希链、图、实际资源清单、原始数据和可选的校验日志。未完成的目录不能用作重放输入。原生重放检查用例与直接输入的图、场景和 HDRI 文件，Windows 另记可执行文件 SHA-256。依赖纹理、着色器源码、驱动和动态缓存未完整封存。哈希能查出文件损坏，不能证明来源可信。只重放可信用例。

`python $agent replay` 还会校验原始包、逐帧比对镜头和操作、分别列出画面和同覆盖范围的原始数据差异，结果写到 `reproduction.json`。计数器缓冲区可能改变，即使最终画面完全相同也会单独报告。更换采集计划时，新增或缺少的采样单独计数，无法比较的部分标为 `inconclusive`。最高精度的判断应从原始数据得出，视频编码和 GIF 调色板都会改变像素。

## 从异常画面定位到资源和像素

先用便宜的短片找到异常帧，再按实际观察到的资源生成采集计划。以下命令使用材质球样例，需具备该样例的场景、纹理和环境资源。PowerShell 7 的重定向可输出 UTF-8，也可显式用 `Set-Content -Encoding utf8`。

```powershell
python $agent run "$examples/DeferredOrbit.json" --executable $exe --output .cache/orbit
python $agent frames .cache/orbit --offset 0 --limit 5
python $agent graph .cache/orbit --frame 2 --pass-name Deferred
python $agent settings .cache/orbit --prefix Deferred.
python $agent resources .cache/orbit --frame 2 --pass-name VBuffer --checkpoint AfterPass
python $agent pixel .cache/orbit --frame 2 --x 164 --y 89
python $agent buffer .cache/orbit --frame 2 --resource streaming.VBuffer.activeHeader --limit 1
python $agent stats .cache/orbit --frame 2 --resource Deferred.color
python $agent export .cache/orbit --frame 2 --resource Deferred.motionVectors --view motion --output .cache/flow.png
python $agent export .cache/orbit --frame 2 --resource Deferred.color --output .cache/lighting.exr

python $agent plan .cache/orbit --frame 1 --at VBuffer/AfterPass --resources VBuffer.depth,VBuffer.visibility --roi 144,64,48,48 |
    Set-Content -Encoding utf8 .cache/inspect.json
python $agent replay .cache/orbit --executable $exe --until-frame 1 --inspect-plan '@.cache/inspect.json' --output .cache/roi
python $agent pixel .cache/roi --frame 1 --x 164 --y 89
```

- `graph` 给出已声明的依赖。`resources` 给出实际经过的边界、纹理尺寸、缓冲区布局、可采集性及限制。资源出现在多个位置时，`plan` 会列出可选的检查点。用 `--at Pass/Checkpoint` 选择一个位置，例如 `--at Deferred/DeferredLighting --resources Deferred.color`。要组合不同位置的区域，可合并多次规划得到的 `captures` 数组。详情见[检查点发现](DebugCheckpointDiscovery.md)。
- `captures` 中每项指定 `frame` 为整数或 `"all"`、`pass`、可选 `checkpoint` 和 `resources` 或 `probes`。默认检查点是 `AfterPass`。纹理使用左上角为原点的 mip 0 `roi`，省略时采左上角一个像素，体纹理另指定 `slice` 和 `sliceCount`。缓冲区按元素给 `offset` 和 `count`。原生默认单帧最多 8 个任务，单任务与单帧回读各限 16 MiB。缩小 ROI 可以减少回读开销。
- `--inspect-plan` 可替换采集清单、保存帧、触发器、路径跟踪、校验和预算。镜头、设置和事件沿用原用例。重新选择探针时请同步更新依赖它的触发器。超过截断帧的触发器可能没有有效采样。
- `pixel` 按检查点给出各层数值和原始存储位。在同一执行、同一检查点、同一采样能取得可见性、可见簇、活跃组、实例与几何记录时，可继续追到实例、材质和 LOD。缺少覆盖时会报告缺失信息。这里提供检查点采样，无法列出每次光栅写入。示例的缓冲区范围针对指定样例，换场景后先查实际布局和容量。
- `export` 的 PNG 适合查看 `depth`、`normal`、`normal01`、`motion`、`visibility`、`invalid` 或单通道。NPY 保持原始通道顺序与存储类型。EXR 输出数值通道，UNORM 归一化，浮点 HDR 保留亮度。查看深度时可以用 `--depth-mode standard|reverse|linear` 指明约定。
- GPU 探针支持注册缓冲区的 `u32`、`i32` 和 `f32` 字段。可选操作有 `count`、`outOfBounds`、`nonFinite`、`minMax`。用 `frame` 查看聚合结果。调试执行编号、渲染执行编号和不同用途的图版本各有独立含义，工具按采样戳核验关联。

### 验证着色器路径

```powershell
python $agent run "$examples/CornellPath.json" --executable $exe --output .cache/cornell
python $agent trace .cache/cornell --frame 2 --x 148 --y 50 --sample 1
```

`pathTrace` 选择独立的 OpenPBR ray-query 路径追踪 Pass、目标帧以及 1 到 8 个像素。使用最终着色视图，关闭缓存、累积和降噪引导，最大深度设为 3，独立路径暂不支持含毛发的场景。表格至少需要 104 列，每个选中像素占 16 行。插桩会改变执行开销。

`trace` 返回着色器实际记录的样本、命中、散射、光照、随机数和提交参数。若同一次采样还抓取了对应的 `.color`，则对比所有样本的平均辐射度与颜色读回，报告 `maxAbsoluteError`。此功能只覆盖已插桩的着色路径。

## 给每次代码修改做对照

准备两份相同场景、相同相机、相同帧范围的诊断包，设 `saveFrames` 为 `"all"`，使用一致的采集范围。可用同一可执行文件运行两个设置版本，也可分别运行两个构建。

```powershell
python $agent compare .cache/before .cache/after --output .cache/diff
python $agent localize .cache/before .cache/after
python $agent report .cache/after --baseline .cache/before --count 40 --width 768 --output .cache/review
python $agent sheet .cache/after --count 8 --output .cache/keyframes.png
```

默认逐像素比较 RGB，无容差。可通过 `--frames 1,2,3`、`--roi x,y,w,h` 和 `--resource Pass.color` 缩小范围。以原始数值单位指定 `--tolerance`，超出容差才统计坏像素。比如 `--limits '{"badFraction":0.001,"ssim":0.995}'` 要求坏像素比例不高于 0.1%，SSIM 不低于 0.995。PSNR 和 SSIM 为下界，MAE、RMSE、maxAbs 和 badFraction 为上界。NaN 或 Inf 总会导致失败。HDR 请用 `--peak` 指明固定信号范围。场景、直接输入哈希或镜头不一致时默认拒绝，确认需要跨条件比较后可对 `compare` 单独使用 `--allow-different`。

`localize` 将第一次最终画面哈希不一致的帧与首次采到中间纹理差异的帧分别报告，可加 `--frame` 锁定检查帧。它按逻辑名称、检查点、布局和覆盖范围逐字节匹配，单独列出缺失或重复项。当检查点顺序不同、采样不足时，不能断言哪一层先变。要定位首次异常，可在该帧对两组各用一次 `plan` 与 `replay --inspect-plan` 补采。这个结果用于缩小排查范围，不能单独证明因果关系。

若画面相同，只有缓冲区不同，`localize` 会选取首次采到原始数据差异的帧。对可见簇记录，`visibilityDelta` 在两侧的采集范围和基址一致、且同一检查点有相同的完整可见性输出时，分别统计变化槽位、画面引用槽位及二者的交集。条件不足时返回 `inconclusive`。即使交集为零，也不能推断其他 Pass 或后续帧没有使用这些记录，严格重放仍保留字节差异。

### 闪烁与拖影

```powershell
python $agent temporal .cache/orbit --motion Deferred.motionVectors --depth Deferred.deviceDepth --depth-tolerance 0.03 --output .cache/temporal
```

使用当前帧到前一帧的 UV 位移，像素单位改用 `--units pixels`。对齐亮度后统计残差和沿运动轨迹的二阶差分。具备采样抖动记录时计入抖动差值。深度以线性距离做相对阈值剔除，切镜与图重建会中断连续序列。移动镜头缺少运动向量，或有效覆盖不足 `--min-coverage`（默认 0.8）时，相关结论为证据不足。可给 `--max-residual` 与 `--max-flicker` 指定 P95 上限。配合 `--reference` 可观察旧帧颜色残留比例。光照变化、遮挡和内插也会引入残差。

## 实时单步与事务

Windows 下可用同一登录会话的命名管道。启动编辑器时显式传 `--debug-control` 即可启用帧边界控制。要在离线用例的第 0 帧之前等待，第一终端先运行以下命令，记录 `LookDevDebugControl` 返回的会话标识。

```powershell
& $exe --case "$examples/Calibration.json" --debug-bundle .cache/interactive --debug-control --start-paused
```

另开终端，先设置上文的 `$ctl`，再用 `list` 找到对应的进程，下面的 PID 和会话标识请替换为本次实际值。

```powershell
& $ctl --json list
$target = @('--pid', '12345', '--session', 'SESSION_FROM_HELLO', '--json')
& $ctl @target playback state
& $ctl @target settings list --prefix FinalBlit.
& $ctl @target transaction begin
& $ctl @target settings set FinalBlit.calibrationPattern false
& $ctl @target camera get
& $ctl @target playback step 1
& $ctl @target playback state
& $ctl @target transaction rollback
& $ctl @target history reset
& $ctl @target playback resume
```

- 等 `stepsRemaining` 为 0 并且 `paused` 为真再进行下一轮修改。运行中用 `playback pause`。只在下一帧渲染前应用命令，离线用例在暂停状态下连续 5 分钟没有控制命令会超时。事件脚本先于同帧的在线操作执行。避免和用例内的事务嵌套。
- `settings get KEY` 返回类型、当前值、边界或枚举选项。值是 JSON，字符串需要保留双引号。寄存于图中的数值、布尔、颜色、向量与枚举按实际类型校验。编辑器支持图参数和相机，离线预览另支持 `lighting.exposureEV100`、自动曝光、太阳和场景灯强度。
- `camera set '{"eye":[0,2,4]}'` 默认切镜。离线交互产生的有效状态变更会写入最终用例，后续可无连接重放。只使用环境变量注册服务时不开放这些新增写操作。
- `--frame` 在 `metallicctl` 中选择已有的调试快照执行编号。不能同时传 `--job` 或 `--capture`。历史 GPU 内容需要用 `--replay` 还原。在线控制响应有无损整数标签，`python $agent live --ctl $ctl --pid 12345 --session SESSION_FROM_HELLO --method playback.state` 会解码这些值。

## 单独做性能实验

```powershell
python $agent run "$examples/Benchmark.json" --executable $exe --output .cache/perf
python $agent perf .cache/perf
python $agent perf .cache/perf --section --top 5
python $agent experiment "$examples/Benchmark.json" --executable $exe --variant '{}' --blocks 2 --output .cache/aa
```

这里的 A/A 用于观察噪声。指定不同设置时把 `--variant` 换成 JSON 对象，跨构建时另传 `--candidate <另一个 LookDev.exe>`。实验先独立渲染 A/B 无损画面，视觉门槛通过后才运行每组四个独立进程，顺序为 A、B、B、A。报告位于 `experiment.json`。短校准用例只用于检查流程，评估优化时应选择真实负载与足够的预热、输出帧和重复组数。

`--metric passGpuMs --pass-name Deferred` 可衡量指定 Pass。结果包含各组中位数对数比的 95% t 区间、同配置间波动和整张图的 GPU 耗时约束。默认要求收益下界超过 3%、噪声下限和组内波动，且渲染图 GPU 退化不超过 2%。单次 `perf-compare` 只描述两份基准的分布差异。缺失、溢出或未解析的 GPU 计时会阻止通过。

图 GPU 时长、图 CPU 时长、同步离屏渲染墙钟耗时分别报告。Pass 及子区间可能重叠，不能把它们相加当作总帧时间。这里不含桌面呈现、应用交互和显示同步。诊断采集中的耗时仅供定位。更多性能工具见 [PerfCapabilities](PerfCapabilities.md)。

## 接入 MCP

在 MCP 客户端使用本地 stdio 进程，设定绝对路径，并将工作目录设为仓库根目录。下面的最小配置只授权读取现有证据。客户端可以从 `metallic_case_schema`、`metallic_summary`、`metallic_verify` 开始，用 `metallic_preview` 取小图，然后按需要调用 `metallic_resources`、`metallic_plan`、`metallic_localize`、`metallic_pixel` 和 `metallic_trace`。

```json
{
  "mcpServers": {
    "metallic": {
      "command": "python",
      "args": ["-B", "E:/metallic/Tools/MetallicAgent.py", "mcp", "--root", "E:/metallic/.cache"]
    }
  }
}
```

所有工具路径均使用授权根目录下的相对路径和正斜杠。建议给每个任务一个独立目录，不向不可信客户端开放敏感目录。对于上述配置，用 `{"bundle":"orbit","frame":2,"x":164,"y":89}` 调用 `metallic_pixel` 即可复用前面的结果。

| 启动参数 | 额外开放的能力 |
| --- | --- |
| `--outputs <已存在的目录>` | 在指定目录创建新报告和导出文件。若需立刻读回结果，让输出位于可读根目录下 |
| 再加 `--executable <受信任的 LookDev.exe>` | 运行、重放项目内置样例。调用者无法指定可执行文件或显式场景和 HDRI 路径。可另指定 `--ffmpeg` 开放录制 |
| `--ctl <metallicctl.exe> --pid N --session ID` | 只连接指定进程和会话，默认允许查询，另加 `--allow-control` 才允许设置、单步或调试任务 |

本地服务按 MCP [初始化](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)、[stdio 传输](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)和[工具调用](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)约定协商版本、列举和调用工具。服务不会自动注册，也不启动 HTTP 端口。单条请求上限 1 MiB，文字工具结果上限 192 KiB，预览最长 640×480。建议缩小 ROI 或用分页参数。

## 退出码与回归

Python CLI 默认在 stdout 返回一条 JSON。`--pretty` 放在子命令之前。对象参数可传 JSON 或 `@文件`，数组参数用逗号分隔。

| 退出码 | 状态 | 建议动作 |
| --- | --- | --- |
| 0 | `ok` 或 `passed` | 前者表示完成查询或采集，后者表示指定检查通过 |
| 1 | `failed` | 检查超出门槛的帧、原始数据或性能报告。报告仍可能已完整生成 |
| 2 | `error` | 检查命令、运行依赖、目标目录、完整性和进程日志 |
| 3 | `inconclusive` | 补采缺失资源、提高有效覆盖或增加独立采样 |

```powershell
python -B tests/debug/TestMetallicAgent.py
python -B tests/editor/RunLookDevDebugSmoke.py --executable $exe --arguments-only
python -B tests/editor/RunLookDevDebugSmoke.py --executable $exe --ctl $ctl --validation --path-trace
python -B tests/editor/RunLookDevRecordSmoke.py --executable $exe --ffmpeg (Get-Command ffmpeg).Source
```

原生核心与 CLI 还有 `MetallicDebugTests` 和 `MetallicCtlArgumentsTests`。缺少 Python 依赖导致的测试跳过、不可用的 SDK 和未运行的 GPU 场景都应单列为未验证。
