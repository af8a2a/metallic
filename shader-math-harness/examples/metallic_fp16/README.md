# Metallic 项目 FP16 用例

该用例集扫描 Metallic 源码，并用独立的 Shader Math Harness 对已有量化路径做数值对照。每个用例给出输入单位、精度分支、数学参考、源码位置、生成的 Slang、CSV 和 HTML。独立图像探针使用相同的 Slang gfx Vulkan 后端，直接写入并回读 R、RG 和 RGBA 的 16 位及 32 位浮点纹理。

在仓库根目录的 x64 MSVC 开发终端，使用已配置的 harness 构建目录、Slang SDK、Python 3 和 Vulkan 设备运行。

```powershell
cmake --build build-shader-math-harness --target MetallicShaderMathHarness MetallicFP16ImageProbe
python -B shader-math-harness/examples/metallic_fp16/run.py
```

打开 `shader-math-harness-output/project-fp16/report.html`。可以使用 `--cli`、`--image-probe` 和 `--out` 指定可执行文件及报告目录。生成数据保存在 Git 忽略的输出目录。直接复跑某个标量用例时，将该用例的 `.slang` 和 `.csv` 交给 harness 的 `run` 子命令。

源码索引记录注释过滤后的实际代码、文件行号、Slang 图像格式和 CPU 端的格式声明。报告列出已核对的调用关系及变体条件。运行时动态绑定和不同场景的工作负载需要单独验证。
