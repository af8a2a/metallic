# RenderGraph 自动同步架构与当前边界

本文档记录 Metallic RenderGraph 自动同步计划器（`GraphAccessPlan`）、瞬态资源复用计划器（`GraphResourceAliasPlan`）以及执行器/Vulkan RHI 同步后端的当前已实现范围与明确边界。

## 1. 已实现能力

### 1.1 精确子资源与逻辑视图（Issue #60）

- **Buffer 字节区间（`BufferSlice` / `BufferRange`）**：
  - `GraphAccessResource` 支持物理分配标识 `allocationId`、底层缓冲尺寸 `bufferSize` 与视图子区间 `bufferRange`；`makeGraphAccessBufferResource(const BufferSlice&, ...)` 可直接从经过校验的 `BufferSlice` 构造资源描述。
  - `GraphAccessUse` 支持相对视图的 `bufferRange`（`declaredGraphBufferRangeAccess` / `declaredGraphBufferSliceAccess`），`RenderGraphField::byteRange(offset, size)` 将子区间透传至图执行器。
  - 计划器按半开字节区间 `[begin, end)` 精确切分并合并相邻等价前沿（frontier）：不相交区间不产生伪依赖与伪 barrier，部分重叠区间仅对精确交集生成 barrier，未触及字节保留各自独立的可见性前沿。
- **Texture 子资源（`mip` / `layer` / `aspect`）**：
  - `RenderGraphTypes.h` 定义 `TextureAspectBits`（`Color` / `Depth` / `Stencil` / `DepthStencil`）与 `RenderGraphTextureSubresourceRange`，`RenderGraphField` 提供 `mips()`、`layers()`、`subresource()` 构建器。
  - 计划器在 `(mip, layer, aspect)` 三维子资源盒上执行精确差集切分与相邻合并：支持同 pass 内的不相交子资源读写（如 HZB 读 mip 0 同时写 mip 1）、不同 layer 独立写入后的读端合并、以及 `Depth` 与 `Stencil` aspect 独立追踪。
  - 录制层（`recordGraphAccessBarriers` / `recordGraphAccessPostBarriers`）向 `TextureBarrierDesc` / `TextureQueueOwnershipBarrierDesc` 传入精确解析的 `TextureSubresourceRange`，向 `BufferQueueOwnershipBarrierDesc` 传入精确 `BufferSlice::subslice()`。
- **共享物理分配的多视图别名（Aliased Views）**：
  - 多个 `GraphAccessResource` 指向相同非零 `allocationId` 时，计划器在同一物理域上统一追踪 hazard；重叠视图自动在精确交集上建立同步与布局转换，并拒绝重叠区域上存在矛盾初始状态的声明；不相交视图保持独立前沿与独立初始状态。
- **未初始化读取拒绝与无序多写者拒绝**：
  - 当资源设置 `requireInitialization = true`（图内 aliased transient 资源自动启用）或计划器选项启用 `GraphAccessPlanOptions::rejectUninitializedReads` 时，读取任何仍处于未初始化/Undefined 状态的字节或 `(mip, layer, aspect)` 子区（含未覆盖 `overwrites = true` 的 RMW）会直接返回 `Error::InvalidArgument`。
  - 当提供 `GraphAccessPlanOptions::explicitDependencies` 或启用 `validatePassOrdering` 时，计划器执行 DAG 拓扑排序并检查全部无序 pass 对：拒绝无序重叠多写者（含跨 aliased views）、无序重叠 W/R、无序冲突 texture layout、无序跨 queue family 访问 exclusive 资源，以及显式依赖环；同时拒绝同 pass 内不同视图或部分重叠区间上的重叠多写者。不相交子资源的并行写入合法通过。

### 1.2 Exclusive Queue-Family Ownership Transfer（Issue #60）

- **RHI 原生接口**：
  - `Queue` 暴露 `queueFamilyIdentity()` 与 `sameQueueFamily()`。
  - `CommandBuffer::synchronizeQueueOwnership(const QueueOwnershipBarrierDesc&)` 面向 `VK_SHARING_MODE_EXCLUSIVE` 图像与缓冲发出不可合并的 `VkImageMemoryBarrier2` / `VkBufferMemoryBarrier2`（即使在 `VK_KHR_unified_image_layouts` 下 `oldLayout == newLayout` 也不降级为 `VkMemoryBarrier2`），并在边界严格校验双端 queue family 互异、独占共享模式、子资源/字节范围合法性、Release 空 `after` scope、Acquire 空 `before` scope 与队列族布局兼容性。
- **计划器与执行器配对 Release / Acquire**：
  - `RenderGraphField::exclusiveQueue(true)` 创建单队列族 `VK_SHARING_MODE_EXCLUSIVE` 图资源；`GraphAccessPass` 携带物理 `queueFamily` 与 `queueType`。
  - 当独占子资源在两个不同物理 queue family 之间转移且需要保留内容时，计划器在释放 pass 的 `postBarriers` 写入 `GraphAccessQueueOwnershipOp::Release`，在获取 pass 的 `barriers` 写入配对的 `GraphAccessQueueOwnershipOp::Acquire`，并向获取 pass 写入 `predecessors` 以确保执行器生成跨队列 timeline semaphore 信号/等待。
  - 当源或目标布局在另一队列族不合法时（例如 Graphics `ColorAttachment` -> Compute `ShaderRead`，或 Copy `TransferDestination` -> Graphics `ShaderRead`），计划器自动在源队列 release 之前或目标队列 acquire 之后插入兼容的同队列族布局转换；同物理 queue family（即使逻辑队列句柄不同）不生成多余 QFOT。
  - 跨帧或同帧的纯覆写访问（`overwrites = true` 或无读 access bit 的纯写）允许新队列族直接从 `Undefined` 丢弃旧内容并安全接管独占所有权，无需回溯上一帧队列记录 release。
  - 执行器在 `prepareNode` / `recordNode` / `executeNode` 与 `ProviderProducer` 路径均按「pre-pass：`aliasMemory` -> `Acquire` -> 本地 barrier；post-pass：pre-release 转换 -> `Release`」顺序录制，主线程推进资源 `state` 与 `ownerQueue`，并行录制 worker 仅只读访问计划数据。

### 1.3 子资源感知瞬态复用与 Execution Viewer 内存统计（Issue #60）

- `GraphResourceAliasCandidate` 支持可选的 `subresourceUses`（覆盖 `BufferRange` 与 `RenderGraphTextureSubresourceRange`），`GraphResourceAliasHandoff` 扩展 `activationPasses` 以支持多 pass/并行子资源初始化器。
- 当瞬态候选资源存在子资源访问声明时，`buildGraphResourceAliasPlan()` 验证子资源边界、拒绝无序重叠写冲突，并证明所有被读取或非初始化写入的子区在复用前均由初始化写覆盖；未通过覆盖证明的候选自动排除出 aliasing（回退独立分配，`kNoGraphResourceAliasSlot`）而不会复用脏物理内存。
- `RenderGraphExecutor` 为子资源复用槽位同步所有 `activationPasses` 的前驱与 `aliasMemory` / `Undefined` discard barrier，并在 `RenderGraphExecutionSnapshot::textureMemory` 与 `bufferMemory` 中精确汇总独立逻辑字节、去重物理 backing 字节、节省字节及逐 slot 成员分解，供 `RenderGraphExecutionViewer` Memory 面板直接展示与校验。

### 1.4 既有自动同步基础

- 跨 pass 图资源、RTAS（普通 TLAS / PTLAS）、内部计算/混合阶段（`executeComputeStages` / `executeStages`）、Provider 资源与条件隐藏 `ProviderProducer`、声明式 `temporalRead` / `temporalWrite` 环形历史、以及同计划内按 `(queue, stage, access)` 去重 RAW 可见性前沿均沿用统一 `buildGraphAccessPlan()` / `recordGraphAccessBarriers()` 管线。

---

## 2. 当前边界

以下边界明确区分「当前 RenderGraph 自动同步已覆盖范围」与「仍由外部/不透明子系统或保守路径承担的职责」：

1. **动态 Bindless / Buffer Device Address (BDA) 可达集合**：
   - 图编译器只依据静态/声明的 `RenderGraphField`、`GraphAccessUse` 与 `RenderGraphResourceRequestBuilder` 推导同步。着色器内部经由无类型指针（BDA）、间接表或 bindless 索引动态解引用的未声明资源集合不在自动同步推导范围内；此类访问仍需通过显式声明对应图资源/子资源范围、或由拥有该域的 subsystem/pass 自行维护内部同步边界。
2. **不透明子系统与第三方 SDK 内部同步（Opaque Subsystems）**：
   - 具有未声明隐式访问或私有 GPU 资源的子系统与 SDK（包括 `GPUSceneSubsystem`、`StreamerSubsystem` / Meshlet streaming 内部上传与遍历状态、`NRDDenoisePass` / NRD 私有池与内部管线、`StreamlineDLSSPass` / Streamline 与 DLSS-NR、`LumenRadianceCachePass`、`VirtualShadowMapPass` 等）通过 `RenderGraphExternalDomainContract` 声明保守域边界，其**内部**私有资源、SDK 内部命令与第三方同步仍由各自子系统/SDK 负责；RenderGraph 仅保证进出其已声明图边界时的同步与跨帧保守顺序。
3. **跨帧未配对的外部独占资源（External Cross-Frame Exclusive Imports）**：
   - 对于同帧内由 RenderGraph 计划并配对 Release/Acquire 的 `VK_SHARING_MODE_EXCLUSIVE` 资源，执行器已完成精确 QFOT 同步，不再触发 `#60` 保守拦截。
   - 但若外部历史/Provider 预先分配了 `VK_SHARING_MODE_EXCLUSIVE` 资源，且当前帧消费者运行在不同 queue family 上同时帧内**不存在**对应源队列族的释放 pass（无法在已完成的上一帧命令缓冲中补录 Release），同步计划与 `CrossFrameResourceTracker` 仍按保守边界回退（记录 `#60` 保守回退原因并等待上一帧完成点，或在严格 planner 模式下拒绝无配对 release 的读取）；此类跨帧独占导入仍须由拥有该外部资源的调用方改用 `CONCURRENT` 共享或在上一帧退出前显式释放所有权。
4. **跨队列只读/混合视图与后端布局策略**：
   - 跨帧与外部命令缓冲（`execute(CommandBuffer&, ...)`）入口仍使用已有 completion waits 与保守初始同步范围；同逻辑状态在不同队列或不同逻辑 `ResourceState` 下，即使后端启用 `VK_KHR_unified_image_layouts`（`GENERAL`），计划器仍保留逻辑状态语义，仅在 RHI 层对非 QFOT 同布局转换做合法合并，不宣称跨全局管线的最优 barrier 数量。

## 3. 验证入口

- **CPU 同步计划器与子资源 aliasing 契约测试**：`MetallicRHITestsRenderGraph --gtest_filter="*render_graph_access_plan*"`（覆盖 disjoint/partial `BufferSlice`、texture mip/layer/aspect、aliased views、uninitialized read 拒绝、unordered multi-writer 拒绝、CPU exclusive QFOT 计划、subresource alias 计划）。
- **GPU 跨队列 Exclusive QFOT 与像素一致性测试**：`MetallicRHITestsRenderGraph --rhi-validation --rhi-async-compute --gtest_filter="*render_graph_access_plan_exclusive_queue_ownership_gpu*"`（在 `METALLIC_SLANG_DESCRIPTOR_MODE=mapped` 与 `native` 以及 `preferUnifiedImageLayouts=false/true`、`Joined/Pipelined` 下验证 0 VUID 且输出与单队列参考逐像素一致）。
- **Execution Viewer 子资源 aliasing 内存汇总测试**：`MetallicRHITestsRenderGraph --rhi-validation --rhi-async-compute --gtest_filter="*render_graph_execution_viewer*"`（验证子资源纹理/子区间缓冲 aliasing 真实 GPU 读回、去重物理 backing、slot 汇总字节与 offscreen Viewer 渲染）。
