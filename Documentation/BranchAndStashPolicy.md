# 分支命名与 Stash 归档规则

本文档为 [议题 #70](https://github.com/af8a2a/metallic/issues/70) 确立仓库的分支命名、生命周期、归档与 `git stash` 处置规则，并记录 2026-11-01 积压分支与 stash 的最终清理台账，供维护者与后续 agent 遵循。

## 分支命名规则

- **默认主线**：仓库默认分支为 `modernization`。所有新工作必须从最新 `origin/modernization` 切出，禁止基于长期漂移的个人伞形分支或未推送本地临时提交继续分叉。
- **短生命周期任务分支**：每个分支只承接单一议题或单一可评审切片，并采用下列前缀之一（小写字母、数字与连字符）：
  - `codex/issue-<N>-<short-slug>`（或与议题编号绑定的工作流前缀，如 `swarm/issue-<N>-<short-slug>`）：与 GitHub Issue `#<N>` 强绑定的功能、修复、测试或收口分支。
  - `fix/<short-slug>`：独立缺陷修复。
  - `feat/<short-slug>`：独立特性开发。
  - `docs/<short-slug>`：独立文档、架构决策或退役说明（如 PR #80 `docs/retire-atmospheric-sky-prototype`）。
  - `ci/<short-slug>`：CI 流程、预设或测试矩阵变更。
- **禁止新增长期混合分支**：不再创建 `modernization_/*`、`archive`、`PIX` 等跨子系统、无明确 Issue 归属的长期挂起分支。

## 分支生命周期与归档规则

1. **所有领先主线的分支必须有明确归属**：凡满足 `git rev-list --count origin/modernization..<branch> > 0` 的分支，必须对应一个在跟进的 GitHub Issue 或打开中的 PR；不得静默挂起。
2. **PR 合入与及时清理**：
   - 主线优先采用 PR 合并提交（`merge_method: "merge"`），在 PR 正文开头注明 `Fixes #<N>.`（全部验收标准达成）或 `Refs #<N>.`（阶段性切片）。
   - PR 合并后应及时删除对应本地与远端工作分支。**若使用 squash merge**，原分支相对 `origin/modernization` 的 `git rev-list --count` 仍会显示非零；合并完成后必须核对补丁一致并删除原分支，避免后续维护者或 agent 误判为未合并工作。
3. **陈旧或挂起分支的三类处置**：对无法直接快进合入的旧分支，必须明确落入以下三类结论之一并留下书面记录，然后删除分支：
   - **拆分并合入**：将混合提交按低风险依赖拆为独立 PR 合入（例如 `modernization_/meshlet-compression` 在 Issue #69 下拆分为 PR #97、#98、#99、#109、#113、#114）。
   - **明确退役并建档**：在 `Documentation/` 记录不合入原因、替代入口与回归用例后删除分支（例如 `modernization_/sky` 在 Issue #68 / PR #80 下以 [`AtmosphericSkyPrototype.md`](AtmosphericSkyPrototype.md) 退役）。
   - **确认被主线覆盖后直接删除**：在对应 Issue 或 PR 说明中给出主线替代提交/子系统路径后删除，不再保留空壳历史分支。
4. **证据留档不依赖未合并分支**：需要长期固定某次实验或基准基线时，使用带说明的文档与/或轻量或附注 tag（例如 `pr-74-cpu-jobs-evidence-20261107`），不通过保留未合并分支来存档。
5. **工作区安全边界**：遵循 [`AGENTS.md`](../AGENTS.md) 工作区卫生原则，自动化工具与 agent **不得擅自删除他人本地未推送分支或无关本地修改**；发现本地陈旧分支时在审计记录中注明原因，由仓库所有者确认后清理。

## Stash 规则

- **`git stash` 仅限同一会话内的短时暂存**（例如临时切换分支、变基或排查冲突），任务结束前必须 `pop` 或清理，使 `git stash list` 回归为空。
- **禁止用 stash 保存跨天 WIP 或跨子系统实验**：任何需要保留的未完成工作必须转为带 Issue 编号的分支，或在提炼意图后转为 GitHub Issue 并丢弃不可复用的临时改动。

## 日常自检命令

在仓库根目录执行以下命令核查分支与 stash 状态：

```powershell
# 1. 核查 stash（应为空）
git stash list

# 2. 核查远端领先 origin/modernization 的分支（应全部对应明确的 Issue / PR）
git for-each-ref --format='%(refname:short) %(objectname:short) %(committerdate:short) %(subject)' refs/remotes/origin |
    Where-Object { $_ -notmatch '^origin(/HEAD|/modernization)? ' } |
    ForEach-Object {
        $ref = ($_ -split ' ')[0]
        $ahead = git rev-list --count "origin/modernization..$ref"
        if ([int]$ahead -gt 0) { "$ahead`t$_" }
    }

# 3. 核查本地领先 origin/modernization 的分支
git for-each-ref --format='%(refname:short) %(objectname:short) %(committerdate:short) %(subject)' refs/heads |
    ForEach-Object {
        $ref = ($_ -split ' ')[0]
        $ahead = git rev-list --count "origin/modernization..refs/heads/$ref"
        if ([int]$ahead -gt 0) { "$ahead`t$_" }
    }
```

## 议题 #70 清理与分支处置台账

核查基线：`origin/modernization` @ `bf00240e`（2026-12-14）。

### 1. 2026-11-01 登记的 9 个长期未合并分支（全部已删除）

经本地 `git branch -a` 与远端 `git ls-remote --heads origin` 核验，以下 9 个分支均已清空（远端与本地均不存在）：

| 原分支 | 2026-11-01 领先数 | 处置结论 | 归属与依据 |
| --- | ---: | --- | --- |
| `modernization_/meshlet-compression` | 3 | 拆分合入 / 明确决策后删除 | Issue #69：PR #97/#98/#99/#109/#113/#114 落地回退 BLAS 释放与位置编码验证，[`MeshletTangentFrames.md`](MeshletTangentFrames.md) 明确否决 32 位关节切线帧，[`MeshletPositionEncoding.md`](MeshletPositionEncoding.md) 记录收口状态 |
| `modernization_/sky` | 1 | 明确退役后删除 | Issue #68（已关闭，PR #80 `76454c57`）：[`AtmosphericSkyPrototype.md`](AtmosphericSkyPrototype.md) 记录退役 `0e4e16cf` 原型并由 `WorldEnvironment` + `EnvironmentLightingSubsystem` 替代 |
| `modernization_/gapi-bda` | 1 | 归档后删除 | 原提交已标注 `archived`；`VK_KHR_device_address_commands` 与 BDA 路径已在 `modernization` 主线启用 |
| `modernization-openpbr` | 9 | 被主线覆盖后删除 | OpenPBR 路径追踪与 [`Source/Runtime/Render/Denoising/`](../Source/Runtime/Render/Denoising/) + `External/nrd` 已在主线落地（子模块映射见已关闭的 Issue #71 / `b60004cc`） |
| `editor` | 6 | 被主线覆盖后删除 | SDL3 + ImGui/ImNodes 编辑器、RenderGraph 与 MaterialGraph 独立编辑器已在主线重写落地 |
| `master` | 1 | 被主线覆盖后删除 | 仓库默认主线已切换至 `modernization`，Task/Mesh 驱动的 GPU-Driven 剔除与流送已在主线实现 |
| `gpudriven` | 12 | 被主线覆盖后删除 | 现代 Cluster/Meshlet 流送与 TaskGraph 已在 [`Source/Runtime/Render/Streamer/`](../Source/Runtime/Render/Streamer/) 与 `Source/Runtime/Task/` 重写落地 |
| `PIX` | 1 | 历史归档后删除 | 早期工具归档用途，当前 Windows GPU 抓帧与性能分析已迁移至 Nsight Graphics / Vulkan 工具链 |
| `archive` | 1 | 历史归档后删除 | 早期快照分支，已不再需要作为未合并分支保留 |

### 2. 10 条历史 Stash（全部已清空）

- `git stash list` 返回为空（`0` 条），2026-11-01 登记的 `stash@{0}`–`stash@{9}` 已全部清空。

### 3. 当前 `origin` 上领先 `origin/modernization` 的分支核查

除已合入零领先的历史远端分支与进行中的 PR 分支外，2026-12-14 核查到 `origin` 上所有仍领先 `origin/modernization`（`bf00240e`）的既有分支均有明确 Issue 归属：

| 远端分支 | 领先数 | 最新提交 | 关联 Issue / PR | 处置建议 |
| --- | ---: | --- | --- | --- |
| `origin/codex/issue-19-vsm-light-costs` | 1 | `a0e7f3f9` | Issue #19（已关闭） / Draft PR #124 | 评审合并或关闭 PR #124 后删除分支 |
| `origin/codex/issue-20-vsm-mark-tiles` | 6 | `054ab2eb` | Issue #20（已关闭） / Draft PR #125 | 评审合并或关闭 PR #125 后删除分支 |
| `origin/codex/issue-69-tests-streaming-gpu-regressions` | 3 | `309d644b` | Issue #69 / PR #99（已合入 `bee83178`） | 与 PR #99 squash 提交逐字节一致，可直接从 `origin` 清理 |

> **本地历史分支提示**：若开发机仍保留旧本地分支 `modernization_/material`（`2acb57d2`，2026-11-30），其 12 个改动文件中的 11 项 Ancient Rift Valley 4×4 路径改动已由主线提交 `cd92d70f` 合入，其余 1 项 `tests/rhi/VolumetricCloudViewTests.cpp` 改动已被 2026-12-04 之后的体积云测试重构（`e3f6e3cf`、`a577e2b2`）覆盖。遵循工作区卫生原则，自动化流程不自动删除本地分支，仓库所有者确认后可执行 `git branch -D modernization_/material`。
