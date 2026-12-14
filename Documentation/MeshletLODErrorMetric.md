# Meshlet LOD 误差度量对比与保守投影界评估

[议题 #31](https://github.com/af8a2a/metallic/issues/31) 评估 Metallic 当前的流式 Meshlet LOD 投影误差度量与 `vk_lod_clusters` / Nanite 等参考实现之间的差异，并量化「更紧的保守投影界」是否值得替换生产着色器公式。

**技术结论：保持当前生产公式（`meshletLodProjectedError` 与 `meshletLodRayProjectedError`），不替换生产着色器与运行时度量。**

原因如下：

1. **参考实现（`vk_lod_clusters`）在同阈值下选出的 cluster 更少，主要源于其度量对平面透视投影、旋转非均匀缩放与剪切不保守，而不是 Metallic 的保守上界过松。** 换成参考公式属于降低屏幕边缘与仿射变换下的几何质量，不能作为性能优化上报。
2. **在多 primitive 真实场景（`Sponza`、`ABeautifulGame`）中，即使替换为数学上最紧的保守球投影下界（精确 3×3 奇异值 $\sigma_{\max}(A)$ + 球内精确透视雅可比上确界），常规视角的 cut cluster 减少量也仅为 0.0%–3.1%（`Sponza` 室内通道 1.22%–2.98%；闭式切锥界更只有 0.0%–1.68%）。**
3. **结合整帧/整图时间，1%–3% 的 cluster 减少量无法转化为可验证的整帧收益。** 在 `ZorahFull` 1440p 生产基线（`25.31 ms` 整帧、`24.66 ms` RenderGraph GPU）中，HW+SW 光栅 draw 合计仅 `2.99 ms`（12.1%），而 `Stream traversal` 已占 `3.29 ms`（`MiniZorah` RTX 5060 基线中 `LOD frontier` 独占 `1.13 ms` / 14% GPU 帧时）。更复杂的求界公式增加遍历 ALU/寄存器开销，收益落入跨次运行波动（9.75%）以内。
4. **当前公式天然满足 BVH4 球包含单调性、近裁面强制最细（`FLT_MAX`）、显示像素跨分辨率不变性以及剪切/旋转非均匀缩放保守性，不应在缺乏整帧加速证据的情况下引入风险。**

---

## 1. 生产度量与参考公式对照

设相机垂直视场角为 $\mathrm{fov}_y$、内部渲染高度为 $H$、焦距像素系数为 $F = H / (2 \tan(\mathrm{fov}_y / 2))$、近裁面距离为 $n$。对仿射实例矩阵 $M(x) = A x + t$（列向量 $a, b, c$）、组局部包围球 $(c_0, r_0)$ 与局部误差 $e_0$（`maxQuadricError`），变换后相对相机的球心为 $C = A c_0 + t - \mathrm{eye}$，视轴深度 $z = C \cdot f$，径向偏移 $\rho = \sqrt{\max(|C|^2 - z^2, 0)}$，欧氏距离 $d = |C|$。

| 维度 | Metallic Raster (`MeshletLODMetric.slang:12-31`, `MeshletLOD.cpp:398-421`) | Metallic RT (`MeshletLODMetric.slang:46-60`, `MeshletLOD.cpp:532-550`) | `vk_lod_clusters` 参考 (`traversal.glsl:186-214`, `renderer.cpp:653`) | 理论最紧保守球界 (`tight_exact_sphere`) | 闭式切锥保守界 (`tight_tangent_cone`) |
| --- | --- | --- | --- | --- | --- |
| 仿射缩放 $s$ | $s_G = \sqrt{\|A^T A\|_\infty}$（Gershgorin 上界，涵盖剪切） | 同左 $s_G$ | $s_{\text{ref}} = \max(\|a\|, \|b\|, \|c\|)$（**剪切与旋转非均匀缩放不保守**） | 精确最大奇异值 $\sigma_{\max}(A) = \|A\|_2$ | $\sigma_{\max}(A)$ |
| 球半径 $R$ | $r_0 s_G + e_0 s_G + \text{pad}$ | $r_0 s_G + e_0 s_G + \text{pad}$ | $r_0 s_{\text{ref}}$（不含 $+e_0 s$ 误差扩张） | $r_0 \sigma_{\max} + e_0 \sigma_{\max}$ | $r_0 \sigma_{\max} + e_0 \sigma_{\max}$ |
| 近裁面处理 | $z - R \le n \Rightarrow \text{FLT\_MAX}$ | $d - R \le n \Rightarrow \text{FLT\_MAX}$ | $\max(n, d - r_0 s_{\text{ref}})$（钳位，不强制最细） | $z - R \le n \Rightarrow \text{FLT\_MAX}$ | $z - R \le n \Rightarrow \text{FLT\_MAX}$ |
| 透视投影公式 | $\frac{F E}{\min Z} \sqrt{1 + \left(\frac{\rho + R}{\min Z}\right)^2}$ | $\frac{F E}{d - R}$（视角旋转不变） | $\frac{F E_{\text{ref}}}{\max(n, d - r_0 s_{\text{ref}})}$（角分辨率度量，**缺平面拉伸**） | $F E \sup_{P \in B(C, R)} \frac{|P|}{z_p^2}$ | $\frac{F E}{\min Z} \min\!\left(\sqrt{1 + \left(\frac{\rho + R}{\min Z}\right)^2}, \sec(\theta_c + \alpha)\right)$ |
| 默认预算与比较 | `1.5 display px`，严格 `>` | `1.5 display px` + 迟滞 `[1-w, 1]` | `1.0 display px`（直径口径），`>=` | `1.5 display px`，严格 `>` | `1.5 display px`，严格 `>` |

### 关键数学性质

1. **平面透视拉伸与 $\cos^2\theta$ 差异**：透视投影 $(u, v) = F(x/z, y/z)$ 在相机空间点 $P = (\rho_p, 0, z_p)$ 处的雅可比谱范数（亦即小球投影到像平面的椭圆长半轴小误差极限）精确等于：
   $$\|J(P)\|_2 = \frac{F}{z_p}\sqrt{1 + \left(\frac{\rho_p}{z_p}\right)^2} = \frac{F |P|}{z_p^2} = \frac{F}{|P|\cos^2\theta_p}$$
   `vk_lod_clusters` 的 $F E / |P|$ 缺少 $1/\cos^2\theta$ 因子（对应球面角误差，与 Metallic 的 RT 路径 `meshletLodRayProjectedError` 语义一致，而非平面光栅像素误差）。在 16:9 / 60° vFOV 屏幕四角（$\theta \approx 49.7^\circ$），$1/\cos^2\theta \approx 2.39\times$，因此参考度量在边缘系统性低估平面像素误差。这也是参考 `1.0 px` 与 Metallic `1.5 px` 不可直接横向比较的根本原因：屏幕中心参考 `1.0 px` 比 Metallic `1.5 px` 选出**更多** cluster（+10%–22%），而在屏幕四角参考 `1.0 px` 选出**更少** cluster 且实际平面误差仍超出预算。
2. **Gershgorin 缩放上界定理与 `max_col` 的失效边界**：对任意 3×3 实矩阵 $A$ 与格拉姆矩阵 $G = A^T A$，有严格双向界：
   $$1 \le \frac{s_G(A)}{\sigma_{\max}(A)} \le 3^{1/4} \approx 1.3161$$
   对一切刚体旋转、均匀缩放和轴对齐非均匀缩放，$s_G(A) = \sigma_{\max}(A)$（零松弛）；仅在存在非正交列（剪切或「父节点非均匀缩放 × 子节点旋转」$A = S R$）时至多高出 $31.6\%$（常见剪切仅 +7%–9.2%）。相反，`vk_lod_clusters` 的 $\max(\|a\|, \|b\|, \|c\|)$ 在无局部剪切的 `diag(4, 1, 1) * Rz(45°)` 下即跌至 $\sqrt{8.5} \approx 2.9155$（比真实 $\sigma_{\max} = 4.0$ **低估 27.1%**），3D 极限低估可达 $1/\sqrt{3} \approx 0.577$（-42.3%）。
3. **BVH4 球包含单调性**：`LODFrontier.slang:16-70` 与 `MeshletLOD.cpp:644-671` 要求父 BVH 球 $S_{\text{parent}} \supseteq S_{\text{child}}$ 必然满足 $E(S_{\text{parent}}, e_{\text{parent}}) \ge E(S_{\text{child}}, e_{\text{child}})$。若用启发式方法直接丢弃 `radial` 中的 $+R$ 项，光轴上的父球（$\rho = 0$）将低于偏轴子球，**直接破坏 BVH 剪枝正确性**。Metallic 当前公式与 `tight_exact_sphere`、`tight_tangent_cone` 均严格满足球包含单调性。

---

## 2. 同一几何组四维度定量对照（AC1）

完整结构化数据归档于 [MeshletLODMetricComparison.json](MeshletLODMetricComparison.json)，由纯标准库工具 [AnalyzeMeshletLODMetric.py](../Tools/Perf/AnalyzeMeshletLODMetric.py) 在 1920×1080（16:9）、60° vFOV、全组驻留、视锥裁剪（与 Metallic 相同的球-视锥判定）与精确 DAG cut（与 `selectStreamMeshletLodReference` 一致）下生成。

### 输入资产与目录摘要

| 资产 | 文件字节 | Primitive / Instance | LOD 组数 | 世界对角线 | 目录 SHA-256 前 12 位 |
| --- | ---: | ---: | ---: | ---: | --- |
| `Sponza` | 27,471,643 | 103 / 103 | 503 | 37.0958 | `52ae950b1c74` |
| `ABeautifulGame` | 140,976,051 | 49 / 49 | 1,339 | 1.0118 | `d50684f75fea` |
| `OpenPbrDefault` | 7,231,375 | 2 / 2 | 69 | 3.6447 | `06ea22550c9b` |
| `MeetMat` | 6,803,376 | 3 / 3 | 67 | 3.3333 | `1cedd9887fd7` |
| `StandfordBunny` | 3,184,154 | 1 / 1 | 51 | 0.2502 | `379a727cda5a` |
| `ClaireAsian` | 15,323,088 | 9 / 9 | 153 | 2.6162 | `328da0d08728` |

> 注：表中 `maxTrue` 表示该度量选出的最终 cut 上，所有未细化组按真实平面透视球界 `tight_exact_sphere` 评估的最大像素误差；`nc` 表示 `maxTrue` 超过对应阈值（不保守）的 cut cluster 数。`metallic_raster`、`tight_exact_sphere` 与 `tight_tangent_cone` 在全部资产与全部维度上 `nc` 均为 **0**。

### 维度 1：屏幕中心 vs 屏幕边缘 / 四角（含 Sponza 室内视角按角度分桶）

**Sponza 室内通道实际漫游视角（`near = 0.05`，`1.5 display px`）：**

| 视角 | 度量 | Cut Cluster 数 | 相对 Metallic | 近裁面 `FLT_MAX` 组 | Cut 最大真实平面误差 (px) | 不保守 Cluster (`nc`) | 相对最紧界比值 (`p50 / p95 / max`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Courtyard Axial | `metallic_raster` (1.5 px) | 1,722 | +0.00% | 35 | 1.477 | 0 | `1.044 / 2.590 / 5.180` |
| Courtyard Axial | `tight_tangent_cone` (1.5 px) | 1,714 | -0.47% | 35 | 1.477 | 0 | `1.022 / 1.259 / 1.416` |
| Courtyard Axial | `tight_exact_sphere` (1.5 px) | 1,701 | -1.22% | 35 | 1.477 | 0 | `1.000 / 1.000 / 1.000` |
| Courtyard Axial | `metallic_rt` (1.5 px) | 1,653 | -4.01% | 34 | 1.930 | 52 | `0.931 / 0.986 / 1.000` |
| Courtyard Axial | `reference_vk` (1.5 px) | 1,653 | -4.01% | 0 | 1.930 | 52 | `0.923 / 0.985 / 1.000` |
| Courtyard Axial | `reference_vk` (1.0 px 默认) | 1,940 | +12.66% | 0 | 1.255 | 72 | `0.923 / 0.985 / 1.000` |
| Courtyard Diagonal | `metallic_raster` (1.5 px) | 1,844 | +0.00% | 44 | 1.459 | 0 | `1.057 / 2.605 / 5.512` |
| Courtyard Diagonal | `tight_tangent_cone` (1.5 px) | 1,813 | -1.68% | 44 | 1.474 | 0 | `1.029 / 1.131 / 1.256` |
| Courtyard Diagonal | `tight_exact_sphere` (1.5 px) | 1,789 | -2.98% | 44 | 1.474 | 0 | `1.000 / 1.000 / 1.000` |
| Courtyard Diagonal | `metallic_rt` (1.5 px) | 1,702 | -7.70% | 38 | 5.056 | 105 | `0.842 / 0.982 / 0.996` |
| Courtyard Diagonal | `reference_vk` (1.5 px) | 1,690 | -8.35% | 0 | 5.056 | 118 | `0.838 / 0.972 / 0.996` |
| Courtyard Diagonal | `reference_vk` (1.0 px 默认) | 1,922 | +4.23% | 0 | 1.796 | 107 | `0.838 / 0.972 / 0.996` |

Sponza Courtyard Diagonal 按组心视角分桶（仅统计视锥内有限非终结组）：
- **屏幕中心（$<15^\circ$，132 组，25 组近裁面强制最细）**：Metallic/最紧界 `p50 = 1.041`、`p95 = 4.059`、`max = 5.512`；`vk_ref`/最紧界 `p50 = 0.941`（107/107 有限组低于精确平面界）。
- **屏幕中段（$15^\circ\text{–}30^\circ$，172 组，7 组近裁面强制最细）**：Metallic/最紧界 `p50 = 1.062`、`p95 = 2.392`；`vk_ref`/最紧界 `p50 = 0.817`（165/165 低估）。
- **屏幕边缘（$>30^\circ$，48 组，12 组近裁面强制最细）**：Metallic/最紧界 `p50 = 1.195`、`p95 = 1.930`；`vk_ref`/最紧界 `p50 = 0.540`、`max = 0.722`（36/36 低估，中位低估近一半）。

> **为何 Metallic 尾部比值达到 `2.6x–5.5x` 却只多出 1.2%–3.0% cluster？** 因为 `sqrt(1 + ((rho + R) / minZ)^2)` 仅在 $R / \min Z$ 较大时显著放大——这类组恰恰是紧邻相机的粗 LOD 祖先组，其真实平面误差本身就远大于 `1.5 px`（或已落入近裁面 `FLT_MAX`，可见近裁面强制最细组数 35/35、44/44 与最紧界完全一致）。真正决定 cut 位置的细 LOD 边界组满足 $R \ll z$，此处 Metallic 的中位松弛仅 `1.001x–1.057x`。

**受控相机旋转对照（固定相机位置 `1.5 * diag`，旋转 yaw/pitch 将同一批几何移向边缘与四角）：**

| 资产 | 视角 | Metallic 1.5 px (cluster / maxTrue) | Exact 1.5 px (delta) | Tangent 1.5 px (delta) | `vk_ref` 1.5 px (delta / maxTrue / nc) | `vk_ref` 1.0 px (delta / maxTrue) |
| --- | --- | --- | ---: | ---: | --- | --- |
| `Sponza` | Center (0°) | 840 / 1.49 px | 840 (+0.0%) | 840 (+0.0%) | 839 (-0.1% / 1.52 px / 1) | 982 (+16.9% / 1.01 px) |
| `Sponza` | Mid (20° yaw) | 914 / 1.48 px | 893 (-2.3%) | 914 (+0.0%) | 839 (-8.2% / 1.80 px / 51) | 982 (+7.4% / 1.27 px) |
| `Sponza` | Edge (38° yaw) | 1,021 / 1.47 px | 989 (-3.1%) | 1,016 (-0.5%) | 836 (-18.1% / 2.91 px / 157) | 975 (-4.5% / 1.94 px) |
| `Sponza` | Corner (35°/22°) | 1,069 / 1.49 px | 1,054 (-1.4%) | 1,054 (-1.4%) | 836 (-21.8% / 3.20 px / 214) | 975 (-8.8% / 2.27 px) |
| `ABeautifulGame` | Center (0°) | 445 / 1.48 px | 445 (+0.0%) | 445 (+0.0%) | 445 (+0.0% / 1.48 px / 0) | 543 (+22.0% / 1.03 px) |
| `ABeautifulGame` | Edge (38° yaw) | 757 / 1.45 px | 738 (-2.5%) | 757 (+0.0%) | 445 (-41.2% / 4.40 px / 240) | 543 (-28.3% / 4.40 px) |
| `ABeautifulGame` | Corner (35°/22°) | 860 / 1.44 px | 796 (-7.4%) | 817 (-5.0%) | 445 (-48.3% / 6.91 px / 263) | 543 (-36.9% / 6.91 px) |
| `StandfordBunny` | Corner (35°/22°) | 261 / 1.31 px | 248 (-5.0%) | 248 (-5.0%) | 145 (-44.4% / 2.93 px / 103) | 145 (-44.4% / 2.93 px) |
| `ClaireAsian` | Corner (35°/22°) | 441 / 1.44 px | 425 (-3.6%) | 441 (+0.0%) | 264 (-40.1% / 3.55 px / 173) | 324 (-26.5% / 3.55 px) |

### 维度 2：近裁面距离扫频

| 资产 | 相机距离 | Metallic 1.5 px (cluster / nearInf) | Exact 1.5 px (delta / nearInf) | Tangent 1.5 px (delta) | `vk_ref` 1.5 px (delta / maxTrue / nc) | `vk_ref` 1.0 px (delta / maxTrue) |
| --- | --- | --- | --- | ---: | --- | --- |
| `Sponza` | `0.30 * diag` | 1,699 / 19 | 1,675 (-1.4%) / 19 | 1,699 (+0.0%) | 1,470 (-13.5% / 3.54 px / 203) | 1,777 (+4.6% / 1.66 px) |
| `Sponza` | `0.55 * diag` | 1,254 / 6 | 1,254 (+0.0%) / 6 | 1,254 (+0.0%) | 1,217 (-3.0% / 1.84 px / 71) | 1,378 (+9.9% / 1.31 px) |
| `Sponza` | `0.85 * diag` | 1,043 / 0 | 1,043 (+0.0%) / 0 | 1,043 (+0.0%) | 1,031 (-1.2% / 1.60 px / 14) | 1,209 (+15.9% / 1.08 px) |
| `Sponza` | `1.50 * diag` | 840 / 0 | 840 (+0.0%) / 0 | 840 (+0.0%) | 839 (-0.1% / 1.51 px / 1) | 982 (+16.9% / 1.01 px) |
| `Sponza` | `3.00 * diag` | 675 / 0 | 675 (+0.0%) / 0 | 675 (+0.0%) | 675 (+0.0% / 1.49 px / 0) | 741 (+9.8% / 0.99 px) |
| `ABeautifulGame` | `0.30 * diag` | 2,600 / 48 | 2,416 (-7.1%) / 48 | 2,442 (-6.1%) | 1,647 (-36.7% / 8.26 px / 550) | 2,118 (-18.5% / 8.26 px) |
| `ABeautifulGame` | `0.55 * diag` | 1,380 / 19 | 1,323 (-4.1%) / 19 | 1,334 (-3.3%) | 1,129 (-18.2% / 4.24 px / 216) | 1,446 (+4.8% / 4.24 px) |
| `ABeautifulGame` | `1.50 * diag` | 445 / 1 | 445 (+0.0%) / 1 | 445 (+0.0%) | 445 (+0.0% / 1.48 px / 0) | 543 (+22.0% / 1.03 px) |

在小型单物体 LookDev 资产（`OpenPbrDefault` 69 组、`MeetMat` 67 组、`StandfordBunny` 51 组）中，由于单个粗组包围球占整个物体直径的较大比例，在 `0.55 * diag` 特定距离处 `tight_exact_sphere` 可能提前跨过一个离散层级（如 `OpenPbrDefault` 444 → 334，`StandfordBunny` 447 → 388）；但在多 primitive 真实场景（`Sponza`、`ABeautifulGame`）中，局部组相对场景尺度更小，近裁面强制最细组数与 `tight_exact_sphere` **完全一致**，切锥闭式界在 `Sponza` 全部 5 档距离上甚至减少 **0 个 cluster**。

### 维度 3 与维度 4：非均匀缩放与剪切

| 变换类型 | $\sigma_{\max}(A)$ | Metallic $s_G$ | `vk_ref` $s_{\text{ref}}$ | `Sponza` Met / Exact / `vk1.5` (maxTrue, nc) | `ABeautifulGame` Met / Exact / `vk1.5` (maxTrue, nc) |
| --- | ---: | ---: | ---: | --- | --- |
| 均匀缩放 `diag(1,1,1)` | 1.0000 | 1.0000 (+0.0%) | 1.0000 (+0.0%) | 887 / 887 (+0.0%) / 869 (1.53 px, 16) | 527 / 490 (-7.0%) / 490 (1.44 px, 0) |
| 轴对齐非均匀 `diag(4,1,1)` | 4.0000 | 4.0000 (+0.0%) | 4.0000 (+0.0%) | 853 / 853 (+0.0%) / 853 (1.47 px, 0) | 520 / 483 (-7.1%) / 473 (1.52 px, 12) |
| 旋转父级非均匀 `diag(4,1,1)*Rz(45°)` | 4.0000 | **4.0000 (+0.0%)** | **2.9155 (-27.1%)** | 853 / 853 (+0.0%) / 762 (-10.7%, **2.08 px**, 118) | 520 / 483 (-7.1%) / 380 (-26.9%, **2.12 px**, 127) |
| 3D 旋转非均匀 `diag(4,1,0.5)*R(55°)` | 4.0000 | 4.3337 (+8.3%) | **2.9329 (-26.7%)** | 929 / 853 (-8.2%) / 763 (-17.9%, **2.10 px**, 116) | 520 / 483 (-7.1%) / 387 (-25.6%, **2.06 px**, 119) |
| 2D 剪切 `k=1` | 1.6180 | 1.7321 (+7.0%) | **1.4142 (-12.6%)** | 889 / 870 (-2.1%) / 837 (-5.8%, **1.67 px**, 39) | 537 / 473 (-11.9%) / 439 (-18.3%, **1.72 px**, 39) |
| 2D 剪切 `k=3` | 3.3028 | 3.6056 (+9.2%) | **3.1623 (-4.3%)** | 929 / 853 (-8.2%) / 842 (-9.4%, **1.56 px**, 20) | 537 / 473 (-11.9%) / 473 (-11.9%, 1.50 px, 0) |
| 3D 剪切 `(1,1,1)` | 2.2470 | 2.4495 (+9.0%) | **1.7321 (-22.9%)** | 910 / 870 (-4.4%) / 764 (-16.0%, **2.11 px**, 125) | 537 / 473 (-11.9%) / 387 (-27.9%, **2.12 px**, 107) |

结论清晰：
- 在无剪切的常见场景变换（刚体、均匀缩放、轴对齐非均匀缩放、2D 旋转父级非均匀缩放）中，Metallic 的 Gershgorin 缩放**精确等于** $\sigma_{\max}(A)$。
- `vk_lod_clusters` 的 `max(|a|, |b|, |c|)` 即使在无局部剪切的「父非均匀缩放 + 子旋转」场景图节点下也会低估 27.1%，导致真实误差超预算至 `2.08–2.18 px`。

---

## 3. 整帧与整图时间边界（AC5）

**cluster 数下降绝不等同于性能提升。** 任何关于 LOD 度量替换的效率判断必须放在整帧 / 整图时间占比与弹性约束下审视：

| 已归档生产基线 | 硬件与分辨率 | 整帧时间 (Host) | 整图 GPU 时间 | 与 LOD 度量直接相关的分项 | 与本结论的关系 |
| --- | --- | ---: | ---: | --- | --- |
| [ZorahFullPerformanceBaseline20260930.json](ZorahFullPerformanceBaseline20260930.json)（3 次独立进程中位数） | RTX 5070 Ti，输出 2560×1440 / 渲染 1707×960 | `25.31 ms` mean (`p50 = 25.20 ms`, `p95 = 31.75 ms`, 进程均值相对跨度 `9.75%`) | `24.66 ms` (`RenderGraph envelope`) | `VBuffer = 8.83 ms`（35.8%）：其中 `Stream traversal = 3.29 ms`（13.3%），`Visibility raster = 5.36 ms`（实际 Early+Late HW/SW 光栅 draw 合计 `2.99 ms` / 12.1%）；`Deferred / Path trace shading = 13.85 ms`（56.2%）；`DLSS + AutoExposure = 1.54 ms`（6.3%） | 光栅 draw 仅占整图 GPU 的 12.1%。`1.2%–3.0%` 的 cluster 缩减对应的光栅理论上界仅约 `0.04–0.09 ms`（整帧的 `0.15%–0.35%`），远小于 `9.75%` 进程波动，且容易被 `Stream traversal`（`3.29 ms`）新增 ALU 抵消。 |
| [StreamRasterCostResults.json](StreamRasterCostResults.json)（`before/m1` `return_hold` 300 帧） | RTX 5060 8 GiB，MiniZorah 1080p | `p50 = 8.06 ms` (`p95 = 9.55 ms`) | `p50 = 8.10 ms` (`p95 = 8.71 ms`) | `VBuffer = 4.02 ms`；`Stream traversal = 1.78 ms`（其中 `LOD frontier = 1.13 ms`、`LOD prefix = 0.08 ms`、`LOD emit = 0.09 ms`） | `LOD frontier` 核本身已占总 GPU 帧时 **14.0%**（VBuffer 的 **28.1%**）。若为求更紧球界引入迭代求根或 3×3 三次特征值三角函数，遍历成本增加足以抵消极微弱的光栅减少。 |
| [MiniZorahQualityResult.json](MiniZorahQualityResult.json)（1920×1080，`1.5 px` 目标） | RTX 5070 Ti，RelWithDebInfo | `fixed-0: 11.93 ms` → `fixed-near: 11.35 ms` (-4.9%) | `fixed-0: 8.86 ms` → `fixed-near: 8.23 ms` (-7.1%) | 选出 cluster：`248,855` → `213,532`（**-14.2%**） | 实测整图弹性约 `0.50×` GPU / `0.35×` 整帧（即 cluster 减少 14.2% 仅换来 4.9% 整帧下降）。外推到 1%–3% 的保守界缩减，整帧变化在 0.4%–1.1% 以下。 |
| [MiniZorahCfgRoamResults.json](MiniZorahCfgRoamResults.json)（同路线参考对比，注意原报告局限说明） | MiniZorah 1920×1080 | Metallic `m1 return_hold = 6.35 ms` | Metallic `3.78 ms` vs `vk_lod_clusters` aligned RT `5.36–5.64 ms` | 两者管线形态不同（Metallic 为 VBuffer+CLAS，参考 aligned 仍为 RT），不可归因于单一 LOD 公式 | 再次印证整帧表现由整条渲染与着色管线主导，而非 LOD 度量松紧度。 |

---

## 4. 范围边界与后续准入门槛（AC2 / AC4）

- **位置与属性编码范围声明（AC4 / `0067`）**：本文与议题 #31 **不实现也不验收** meshlet 位置/法线/切线编码。相关自适应位置编码、整页逐位无损回读与关节切线帧实验已由 `0067`（[议题 #69](https://github.com/af8a2a/metallic/issues/69)，PR #127 `03a08a38` 关闭）独立完成并归档于 [MeshletPositionEncoding.md](MeshletPositionEncoding.md) 与 [MeshletTangentFrames.md](MeshletTangentFrames.md)。
- **为什么不在此处修改生产公式（AC2）**：现有生产代码 `Shaders/Modules/GPUDriven/MeshletLODMetric.slang` 与 `Source/Runtime/Render/MeshletLOD.cpp` 保持不变，全部近裁面、jitter、显示像素换算、非均匀缩放与剪切测试契约完全保留，并额外补充了 `RHICPU.meshlet_lod_metric_conservatism_and_bvh_monotonicity` 对屏幕边缘拉伸、旋转非均匀缩放、3D 剪切 $[1, 3^{1/4}]$ 界与 BVH4 包含单调性进行回归守卫。
- **未来若重新提出「更紧的保守投影界」的必要前提**：除非同时满足以下全部条件，否则不要重复开启度量替换实验：
  1. 严格证明球包含单调性（保证 `LODFrontier.slang` BVH4 剪枝不漏叶）及仿射剪切保守性；
  2. 在真实多 primitive 场景（如 Sponza / MiniZorah / ZorahFull）上证明在 `1.5 display px` 与同相机下，HDR / depth / visibility 像素对照无可见退化且 cut cluster 显著下降；
  3. 在同一硬件与可比负载下提供完整的整帧与整图 GPU 时间（含 `Stream traversal / LOD frontier` 与 `Visibility raster` 分项），证明净收益显著大于跨次运行方差。

---

## 5. 复现命令（AC1 / AC3）

```powershell
# 1. 离线工具单元测试（纯标准库，无第三方依赖）
E:\metallic\.venv\Scripts\python.exe -B tests/perf/TestAnalyzeMeshletLODMetric.py -v

# 2. 重新生成 6 组真实 .meshstream.bin 资产的四维度对照 JSON
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/AnalyzeMeshletLODMetric.py `
  --asset "Sponza=E:\metallic\Asset\Sponza\glTF\Sponza.gltf.meshstream.bin" `
  --asset "ABeautifulGame=E:\metallic\Asset\ABeautifulGame\glTF\ABeautifulGame.gltf.meshstream.bin" `
  --asset "OpenPbrDefault=E:\metallic\Asset\LookDev\OpenPbrDefault\OpenPbrDefault.gltf.meshstream.bin" `
  --asset "MeetMat=E:\metallic\Asset\meet_mat.glb.meshstream.bin" `
  --asset "StandfordBunny=E:\metallic\Asset\StandfordBunny\scene.gltf.meshstream.bin" `
  --asset "ClaireAsian=E:\metallic\Asset\LookDev\GroomShowcase\Candidates\ClaireAsian\ClaireAsian.glb.meshstream.bin" `
  --json-out Documentation/MeshletLODMetricComparison.json

# 3. CPU 与 GPU 回归（AC3：在 mapped 与 native 两种描述符模式下分别运行 GPU 套件）
build-ci\tests\MetallicRHICPUTests.exe --gtest_filter="*meshlet_lod*"
build-ci\tests\MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation --gtest_filter="*meshlet_lod*:*stream_clas_cut_readiness*"
```
