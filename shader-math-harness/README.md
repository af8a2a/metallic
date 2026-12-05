# Shader Math Harness

独立的 Vulkan 命令行程序。在同一次 compute dispatch 中，对相同的 FP32 输入运行两种 Slang 实现，读回结果，与逐点 FP64 参考值比较。输出为单个可离线打开的中文 HTML 文件。

## 运行内置示例

在仓库根目录下的 x64 MSVC 开发终端运行。已有兼容的构建目录时直接构建目标。

```powershell
cmake --build build-shader-math-harness --target MetallicShaderMathHarness
.\build-shader-math-harness\MetallicShaderMathHarness.exe demo
```

打开 `shader-math-harness-output/report.html`。示例比较 `sqrt(1+x)-1` 的直接表达式和有理化表达式。输入包含零和从 2⁻⁴⁰ 到 2⁸ 的对数采样，每个倍频程分 64 段。参考值使用实际传入 GPU 的 FP32 输入，在 CPU 上以 FP64 计算有理化公式。

首次在新目录构建时，使用支持 C++23 的编译器、CMake、Ninja 和包含 gfx 的 Slang SDK。已验证的 SDK 版本为 2026.18.2。默认查找仓库的 `External/slang`，独立检出时可通过 `-DSLANG_ROOT=<SDK目录>` 指定。

```powershell
cmake -S shader-math-harness -B build-shader-math-harness -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-shader-math-harness --target MetallicShaderMathHarness
```

Windows 下可将生成的 EXE、`gfx.dll` 与 `slang-compiler.dll` 放在同一目录运行。程序需要 Vulkan 驱动。示例 shader 与 HTML 模板均内嵌于 EXE。

## 测自己的函数

提供两个无额外资源绑定的纯函数 `float baseline(float x)` 和 `float candidate(float x)`。函数可在内部使用其他精度，读回接口为 FP32。按以下格式编写 UTF-8 CSV。每行计作一个样本，重复输入会重复计权。

```csv
input,reference
0,0
0.25,0.1180339887498948482
3,1
```

输入列解析为 FP32。使用舍入后的输入，通过独立、精度足够的数学实现生成参考列。参考列解析为 FP64，支持 FP32 有限范围内的有限值。文件可带 UTF-8 BOM。

```powershell
.\build-shader-math-harness\MetallicShaderMathHarness.exe run shader-math-harness/examples/SqrtDifference.slang shader-math-harness/examples/SqrtDifference.csv --output shader-math-harness-output/custom.html --check
```

## 阅读报告

- **逐样本比较**按绝对误差判断改善、退化或持平。一侧出现 NaN 或无穷时，有限的一侧胜出。双方都非有限时单列计数。
- **误差指标**包含 RMSE、P95、最大绝对误差和最大 ULP 距离。四项使用相同的双方有限子集，该子集为空时显示 `—`。ULP 按到舍入后的 FP32 参考值的浮点步数计算，正负零共用一个位置。变化率以基线为分母，基线为零时显示 `—`。
- **输入区间与代表样本**按输入绝对值的二进制数量级定位变化，并展示可复现的输入、参考值和两侧 GPU 输出。结论仅覆盖提供的样本、设备和编译模式。

普通模式生成报告后返回 `0`。加上 `--check` 时，只要有样本退化或候选产生非有限结果，仍生成报告并返回 `2`。参数、编译、设备或文件错误返回 `1`。

有 Python 3 时可用 `ctest --test-dir build-shader-math-harness -R ShaderMathPrecision --output-on-failure` 运行真实 GPU 端到端测试。
