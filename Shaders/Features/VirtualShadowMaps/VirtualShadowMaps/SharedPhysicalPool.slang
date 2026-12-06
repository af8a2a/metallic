// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

groupshared uint gVsmSharedMissingCount;
groupshared uint gVsmSharedRequested[256];

uint vsmSharedRequestedFine(ShadowPush job)
{
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(job.statistics));
    return statistics[0];
}

// One 2D workgroup grid across all faces replaces sequential per-face dispatches
// for Reset, Count, Admit, and Assign in the shared physical pool path.
[shader("compute")]
[numthreads(64, 1, 1)]
void vsmSharedPoolResetMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush push)
{
    if (group.y >= push.faceCount) { return; }
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(push.jobs));
    ShadowPush job = jobs[group.y];
    vsmResetBody(uint3(group.x * 64u + lane, 0u, 0u), job);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolCountMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush poolPush)
{
    if (group.y >= poolPush.faceCount) { return; }
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(poolPush.jobs));
    ShadowPush push = jobs[group.y];
    if (group.x * 256u >= push.totalPages) { return; }
    RWStructuredBuffer<uint> scratch = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
    if (vsmLocalBlockDead(group.x * 256u, push)) {
        if (lane == 0u) { scratch[push.physicalPageCount + push.totalPages + group.x] = 0u; }
        return;
    }
    uint idX = group.x * 256u + lane;
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
    uint3 counts = uint3(0u);
    if (idX < push.totalPages && vsmLocalPageSlotActive(idX, push)) {
        uint4 entry = pages[idX];
        counts.x = idX + 1u < push.totalPages && (entry.y & 1u) != 0u ? 1u : 0u;
        if ((push.cacheMode & 1u) != 0u && entry.x != 0xffffffffu) {
            uint mappingFlags = scratch[push.physicalPageCount + idX];
            counts.y = mappingFlags & 1u;
            counts.z = (mappingFlags >> 1u) & 1u;
        }
    }
    uint3 prefix = vsmAllocationPrefix(counts, lane);
    if (idX < push.totalPages && counts.x != 0u) { scratch[push.physicalPageCount + idX] = prefix.x; }
    if (lane == 255u) {
        uint3 total = prefix + counts;
        scratch[push.physicalPageCount + push.totalPages + group.x] = total.x;
        if (total.y != 0u) { InterlockedAdd(statistics[18], total.y); }
        if (total.z != 0u) { InterlockedAdd(statistics[19], total.z); }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolAdmitMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush poolPush)
{
    if (group.y >= poolPush.faceCount) { return; }
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(poolPush.jobs));
    ShadowPush push = jobs[group.y];
    if (group.x * 256u >= push.totalPages) { return; }
    RWStructuredBuffer<uint> owners = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
    uint rankOffset = push.physicalPageCount;
    uint blockOffset = rankOffset + push.totalPages;
    if (vsmLocalBlockDead(group.x * 256u, push)) {
        if (lane == 0u) { owners[blockOffset + group.x] = 0u; }
        return;
    }
    uint idX = group.x * 256u + lane;
    RWStructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.pages));
    RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
    uint3 counts = uint3(0u);
#if VSM_COMPACT_SHADOW_VIEWS
    uint fineViewBit = 0u;
#endif
    RWStructuredBuffer<uint4> physicalPool = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.physicalPool));
    uint admittedFine = physicalPool[1u + push.poolFace].x;
    uint physicalOwnerBase = 1u + physicalPool[0].x;
    if (idX == 0u) {
        statistics[1] = admittedFine;
        statistics[2] = statistics[0] - admittedFine;
        statistics[12] = admittedFine + 1u;
    }
    if (idX < push.totalPages && vsmLocalPageSlotActive(idX, push)) {
        uint4 entry = pages[idX];
        bool fine = idX + 1u < push.totalPages;
        if (fine && (entry.y & 1u) != 0u) {
            uint rank = owners[blockOffset + group.x] + owners[rankOffset + idX];
            rank = statistics[0] - 1u - rank;
            if (rank < admittedFine) {
                entry.y |= 2u;
            } else {
                entry.x = 0xffffffffu;
                entry.w = 2u | ((push.cacheMode & 16u) != 0u ? 8u : 0u);
            }
            pages[idX] = entry;
        }
        if (entry.x != 0xffffffffu) {
            owners[entry.x] = idX + 1u;
            physicalPool[physicalOwnerBase + entry.x] = uint4(push.poolFace + 1u, idX + 1u,
                uint(!fine || (entry.y & 2u) != 0u), 0u);
        }
        if (fine && (entry.y & 2u) != 0u) {
            counts.x = entry.x == 0xffffffffu ? 1u : 0u;
            counts.y = entry.x != 0xffffffffu && (entry.w & 2u) != 0u ? 1u : 0u;
            counts.z = entry.x != 0xffffffffu && (entry.w & 3u) == 1u ? 1u : 0u;
#if VSM_CLUSTER_PAGE_BITSET
            if (entry.x != 0xffffffffu && (entry.w & 10u) != 0u) {
                InterlockedOr(owners[vsmClusterPageBitsetOffset(push) + (idX >> 5u)], 1u << (idX & 31u));
#if VSM_COMPACT_SHADOW_VIEWS
                fineViewBit = 1u << entry.z;
#endif
            }
#endif
        }
    }
#if VSM_COMPACT_SHADOW_VIEWS
    vsmPublishFineViewBits(push, fineViewBit);
#endif
    uint3 prefix = vsmAllocationPrefix(counts, lane);
    if (idX < push.totalPages && gVsmAllocationTotal.x != 0u) {
        owners[rankOffset + idX] = counts.x != 0u ? prefix.x : 0xffffffffu;
    }
    if (lane == 255u) {
        uint3 total = prefix + counts;
        owners[blockOffset + group.x] = total.x;
        if (total.y != 0u) { InterlockedAdd(statistics[16], total.y); }
        if (total.z != 0u) { InterlockedAdd(statistics[17], total.z); }
        if (total.x != 0u) { InterlockedAdd(statistics[20], total.x); }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolAssignMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush poolPush)
{
    if (group.y >= poolPush.faceCount) { return; }
    RWStructuredBuffer<uint4> physicalPool = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(poolPush.metadata));
    uint4 face = physicalPool[1u + group.y];
    if (face.y == 0u && face.w == 0u) { return; }
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(poolPush.jobs));
    ShadowPush push = jobs[group.y];
    uint idX = group.x * 256u + lane;
    if (idX >= push.totalPages || !vsmLocalPageSlotActive(idX, push)) { return; }
    RWStructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.pages));
    RWStructuredBuffer<uint> owners = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
    uint blockOffset = push.physicalPageCount + push.totalPages;
    uint4 header = physicalPool[0];
    bool coarse = idX + 1u == push.totalPages;
    uint rank;
    if (coarse) {
        if (face.w == 0u) { return; }
        rank = face.z + face.y;
    } else {
        uint blockBase = owners[blockOffset + group.x];
        if (blockBase == 0xffffffffu) { return; }
        uint localRank = owners[push.physicalPageCount + idX];
        if (localRank == 0xffffffffu) { return; }
        rank = face.z + blockBase + localRank;
    }
    uint ownerBase = 1u + header.x;
    uint physical = physicalPool[ownerBase + push.physicalPageCount + rank].x;
    uint4 evicted = physicalPool[ownerBase + physical];
    if (evicted.x != 0u) {
        ShadowPush victim = jobs[evicted.x - 1u];
        RWStructuredBuffer<uint4> victimPages = resolveNonUniform(ResourceHandle<RWStructuredBuffer<uint4>>(victim.pages));
        RWStructuredBuffer<uint> victimOwners = resolveNonUniform(ResourceHandle<RWStructuredBuffer<uint>>(victim.owners));
        uint virtualPage = evicted.y - 1u;
        uint4 old = victimPages[virtualPage];
        old.x = 0xffffffffu;
        old.w = 2u | ((victim.cacheMode & 16u) != 0u ? 8u : 0u);
        victimPages[virtualPage] = old;
        victimOwners[physical] = 0u;
        if (victim.lightType == 0u && (victim.cacheMode & 16u) != 0u && victim.filterMode == 2u) {
            RWByteAddressBuffer validCoverage = resolveNonUniform(ResourceHandle<RWByteAddressBuffer>(victim.pages));
            validCoverage.Store2(victim.totalPages * 32u + virtualPage * 8u, uint2(0u));
        }
    }
    physicalPool[ownerBase + physical] = uint4(push.poolFace + 1u, idX + 1u, 1u, header.w);
    uint4 entry = pages[idX];
    entry.x = physical; entry.w = 2u | ((push.cacheMode & 16u) != 0u ? 8u : 0u);
    pages[idX] = entry;
    owners[physical] = idX + 1u;
#if VSM_CLUSTER_PAGE_BITSET
    if (idX + 1u < push.totalPages) {
        InterlockedOr(owners[vsmClusterPageBitsetOffset(push) + (idX >> 5u)], 1u << (idX & 31u));
#if VSM_COMPACT_SHADOW_VIEWS
        vsmPublishFineViewBits(push, 1u << entry.z);
#endif
    }
#endif
}

// One workgroup per face prefixes block demand counts in parallel across all
// shared faces, replacing sequential per-face single-group dispatches.
[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolAllocateMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush push)
{
    if (group.x >= push.faceCount) { return; }
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(push.jobs));
    ShadowPush job = jobs[group.x];
    RWStructuredBuffer<uint> scratch = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.owners));
    RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.statistics));
    uint blockCount = (job.totalPages + 255u) / 256u;
    uint blocksPerLane = (blockCount + 255u) / 256u;
    uint first = lane * blocksPerLane, end = min(first + blocksPerLane, blockCount);
    uint offset = job.physicalPageCount + job.totalPages;
    uint count = 0u;
    for (uint block = first; block < end; ++block) { count += scratch[offset + block]; }
    uint prefix = vsmAllocationPrefix(uint3(count, 0u, 0u), lane).x;
    for (uint block = first; block < end; ++block) {
        uint value = scratch[offset + block];
        scratch[offset + block] = prefix;
        prefix += value;
    }
    if (lane == 0u) {
        statistics[0] = gVsmAllocationTotal.x;
    }
}

// Host admission guarantees faceCount <= capacity. One coarse page per face
// is reserved before max-min fair sharing of the remaining fine capacity.
[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolPrepareMain(uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush push)
{
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(push.jobs));
    RWStructuredBuffer<uint4> metadata = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.metadata));
    for (uint physical = lane; physical < push.capacity; physical += 256u) {
        metadata[1u + push.faceCount + physical] = uint4(0u);
    }
    uint clearHeaderQuad = vsmSharedPoolClearHeaderQuad(push.faceCount, push.capacity);
    uint clearInitCount = 1u + 2u * vsmSharedPoolClearBatches(push.capacity);
    for (uint i = lane; i < clearInitCount; i += 256u) {
        metadata[clearHeaderQuad + i] = (i == 0u) ? uint4(0u) : uint4(0u, 1u, 1u, 0u);
    }
    if (lane < push.faceCount && lane < 256u) {
        gVsmSharedRequested[lane] = vsmSharedRequestedFine(jobs[lane]);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        metadata[0] = uint4(push.faceCount, push.capacity, push.jobs, push.frameIndex);
        if (push.faceCount == 0u) { return; }
        uint available = push.capacity - push.faceCount;
        uint waterLevel = available / push.faceCount;
        uint remainder = available % push.faceCount;
        if (push.demandDriven != 0u) {
            uint lower = 0u, upper = available;
            while (lower < upper) {
                uint level = lower + (upper - lower + 1u) / 2u;
                uint needed = 0u;
                for (uint face = 0u; face < push.faceCount; ++face) {
                    uint req = face < 256u ? gVsmSharedRequested[face] : vsmSharedRequestedFine(jobs[face]);
                    needed += min(req, level);
                }
                if (needed <= available) { lower = level; }
                else { upper = level - 1u; }
            }
            waterLevel = lower;
            remainder = available;
            for (uint face = 0u; face < push.faceCount; ++face) {
                uint req = face < 256u ? gVsmSharedRequested[face] : vsmSharedRequestedFine(jobs[face]);
                remainder -= min(req, waterLevel);
            }
        }
        uint requestedFine = 0u;
        for (uint face = 0u; face < push.faceCount; ++face) {
            uint target = face < 256u ? gVsmSharedRequested[face] : vsmSharedRequestedFine(jobs[face]);
            requestedFine += target;
            uint grant = min(target, waterLevel);
            if (push.demandDriven != 0u) {
                if (target > waterLevel && remainder != 0u) { ++grant; --remainder; }
            } else if (face < remainder && target > waterLevel) {
                ++grant;
            }
            metadata[1u + face] = uint4(grant, 0u, 0u, 0u);
        }
        metadata[1u + push.faceCount + push.capacity * 2u] = uint4(requestedFine, 0u, 0u, 0u);
    }
}

uint2 vsmSharedPreviousPhysical(VirtualShadowMapPhysicalPoolPush push, uint index)
{
    if (push.previousHistory != 0xffffffffu) {
        StructuredBuffer<uint2> previous = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(push.previousHistory));
        return previous[index];
    }
    return uint2(index, 0u);
}

uint2 vsmSharedPreviousAssignment(VirtualShadowMapPhysicalPoolPush push, uint physicalPage)
{
    if (push.previousHistory != 0xffffffffu) {
        StructuredBuffer<uint2> previous = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(push.previousHistory));
        return previous[push.capacity + physicalPage];
    }
    return uint2(0u);
}

// Admit for every face has published its local owner table and the disjoint
// global owner records. Requested owners cannot be taken by any other face.
[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolPhysicalMain(uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPush push)
{
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(push.jobs));
    RWStructuredBuffer<uint4> metadata = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.metadata));
    RWStructuredBuffer<uint2> history = resolveUniform(ResourceHandle<RWStructuredBuffer<uint2>>(push.history));
    uint missingBase = 0u;
    uint batchDirtyFine = 0u;
    for (uint face = 0u; face < push.faceCount; ++face) {
        ShadowPush job = jobs[face];
        RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.statistics));
        uint missingFine = statistics[20];
        uint blockCount = (job.totalPages + 255u) / 256u;
        uint blockOffset = job.physicalPageCount + job.totalPages;
        if (missingFine != 0u) {
            RWStructuredBuffer<uint> scratch = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.owners));
            uint blocksPerLane = (blockCount + 255u) / 256u;
            uint firstBlock = lane * blocksPerLane;
            uint endBlock = min(firstBlock + blocksPerLane, blockCount);
            uint localSum = 0u;
            for (uint block = firstBlock; block < endBlock; ++block) {
                if (!vsmLocalBlockDead(block * 256u, job)) {
                    localSum += scratch[blockOffset + block];
                }
            }
            uint blockPrefix = vsmAllocationPrefix(uint3(localSum, 0u, 0u), lane).x;
            for (uint block = firstBlock; block < endBlock; ++block) {
                if (vsmLocalBlockDead(block * 256u, job)) { continue; }
                uint count = scratch[blockOffset + block];
                scratch[blockOffset + block] = count != 0u ? blockPrefix : 0xffffffffu;
                blockPrefix += count;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) {
            StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(job.pages));
            uint4 coarse = pages[job.totalPages - 1u];
            uint missingCoarse = uint(coarse.x == 0xffffffffu);
            uint grant = metadata[1u + face].x;
            metadata[1u + face] = uint4(grant, missingFine, missingBase, missingCoarse);
            missingBase += missingFine + missingCoarse;
            uint dirtyFine = statistics[16] + missingFine;
            statistics[16] = dirtyFine;
            batchDirtyFine |= dirtyFine;
            const bool redrawCoarse = job.enabled != 0u && (coarse.w & 2u) != 0u;
            statistics[21] = uint(redrawCoarse);
            const uint coarseQueue = vsmCacheMetadata(job, kVSMCoarseRasterQueue);
            if (redrawCoarse && coarseQueue != 0xffffffffu) {
                RWStructuredBuffer<uint> work = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(coarseQueue));
                RWStructuredBuffer<uint> cache = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.sampleReserved));
                work[0] = 0u;
                const uint slotsPerGroup = kVSMCoarseRasterSlotsPerTicket * 64u;
                cache[kVSMCoarseRasterDispatchGroups] =
                    job.triangleCount / slotsPerGroup + uint((job.triangleCount % slotsPerGroup) != 0u);
            }
            if ((job.cacheMode & 32u) != 0u) {
                RWStructuredBuffer<uint> scratch = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.owners));
                // Shared allocation uses the global candidate list. This word
                // retains the existing static-merge snapshot ABI for Finalize.
                scratch[blockOffset + blockCount + job.physicalPageCount - 1u] = coarse.w;
            }
        }
    }
    if (lane == 0u) {
        if (push.directBuildGroups != 0u) {
            // All faces belong to the same original rectangle. Keep every row
            // when any fine page needs work, including rows for clean faces.
            uint full = min(push.directBuildGroups, kVSMDrawBatchSize);
            uint tail = 1u + (push.directBuildGroups - 1u) % kVSMDrawBatchSize;
            metadata[vsmSharedPoolDirectBuildArgumentQuad(push.faceCount, push.capacity, false)] =
                uint4(batchDirtyFine != 0u ? full : 0u, push.faceCount, 1u, 0u);
            metadata[vsmSharedPoolDirectBuildArgumentQuad(push.faceCount, push.capacity, true)] =
                uint4(batchDirtyFine != 0u ? tail : 0u, push.faceCount, 1u, 0u);
        }
        gVsmSharedMissingCount = missingBase;
    }
    GroupMemoryBarrierWithGroupSync();

    uint slotsPerLane = (push.capacity + 255u) / 256u;
    uint first = lane * slotsPerLane, end = min(first + slotsPerLane, push.capacity);
    uint ownerBase = 1u + push.faceCount;
    uint candidateBase = ownerBase + push.capacity;
    uint3 counts = uint3(0u);
    if (slotsPerLane <= 8u) {
        uint2 cachedPrior[8];
        uint2 cachedAssign[8];
        uint cachedFlags[8]; // bit 0 = free, bit 1 = owner.z != 0
        uint localCount = end > first ? (end - first) : 0u;
        for (uint i = 0u; i < localCount; ++i) {
            uint2 prior = vsmSharedPreviousPhysical(push, first + i);
            uint4 owner = metadata[ownerBase + prior.x];
            uint2 priorAssignment = vsmSharedPreviousAssignment(push, prior.x);
            bool free = owner.x == 0u && (push.preserveDormant == 0u || all(priorAssignment == 0u));
            cachedPrior[i] = prior;
            cachedAssign[i] = priorAssignment;
            cachedFlags[i] = (free ? 1u : 0u) | (owner.z != 0u ? 2u : 0u);
            if (free) { ++counts.x; }
            else if (owner.z == 0u) { ++counts.y; }
            else { ++counts.z; }
        }
        uint3 prefix = vsmAllocationPrefix(counts, lane);
        uint3 totals = gVsmAllocationTotal;
        uint candidateCount = totals.x + totals.y;
        uint missing = gVsmSharedMissingCount;
        for (uint i = 0u; i < localCount; ++i) {
            uint2 prior = cachedPrior[i];
            uint2 priorAssignment = cachedAssign[i];
            bool free = (cachedFlags[i] & 1u) != 0u;
            bool pinned = (cachedFlags[i] & 2u) != 0u;
            uint rank = free ? prefix.x++ :
                !pinned ? totals.x + prefix.y++ : candidateCount + prefix.z++;
            if (rank < candidateCount) {
                metadata[candidateBase + rank] = uint4(prior.x, prior.y, 0u, 0u);
            }
            bool assigned = rank < missing;
            uint nextRank = assigned ? rank + push.capacity - missing : rank - missing;
            uint lastRequested = assigned || pinned ? push.frameIndex : (free ? 0u : prior.y);
            history[nextRank] = uint2(prior.x, lastRequested);
            history[push.capacity + prior.x] = assigned ? uint2(push.allocationSerialLow, push.allocationSerialHigh) : priorAssignment;
            metadata[ownerBase + prior.x].w = prior.y;
        }
    } else {
        for (uint index = first; index < end; ++index) {
            uint physicalPage = vsmSharedPreviousPhysical(push, index).x;
            uint4 owner = metadata[ownerBase + physicalPage];
            bool free = owner.x == 0u &&
                (push.preserveDormant == 0u || all(vsmSharedPreviousAssignment(push, physicalPage) == 0u));
            if (free) { ++counts.x; }
            else if (owner.z == 0u) { ++counts.y; }
            else { ++counts.z; }
        }
        uint3 prefix = vsmAllocationPrefix(counts, lane);
        uint3 totals = gVsmAllocationTotal;
        uint candidateCount = totals.x + totals.y;
        uint missing = gVsmSharedMissingCount;
        for (uint index = first; index < end; ++index) {
            uint2 prior = vsmSharedPreviousPhysical(push, index);
            uint4 owner = metadata[ownerBase + prior.x];
            uint2 priorAssignment = vsmSharedPreviousAssignment(push, prior.x);
            bool free = owner.x == 0u && (push.preserveDormant == 0u || all(priorAssignment == 0u));
            uint rank = free ? prefix.x++ :
                owner.z == 0u ? totals.x + prefix.y++ : candidateCount + prefix.z++;
            if (rank < candidateCount) {
                metadata[candidateBase + rank] = uint4(prior.x, prior.y, 0u, 0u);
            }
            bool assigned = rank < missing;
            uint nextRank = assigned ? rank + push.capacity - missing : rank - missing;
            uint lastRequested = assigned || owner.z != 0u ? push.frameIndex : (free ? 0u : prior.y);
            history[nextRank] = uint2(prior.x, lastRequested);
            history[push.capacity + prior.x] = assigned ? uint2(push.allocationSerialLow, push.allocationSerialHigh) : priorAssignment;
            metadata[ownerBase + prior.x].w = prior.y;
        }
    }
}

// Publication follows every face's Assign/Build and the public table uploads.
// One writer aggregates six point faces without racing a per-light budget.
[shader("compute")]
[numthreads(256, 1, 1)]
void vsmSharedPoolPublishMain(uint lane : SV_GroupIndex, uniform VirtualShadowMapPhysicalPoolPublishPush push)
{
    if (lane != 0u) { return; }
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(push.jobs));
    StructuredBuffer<uint4> metadata = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.metadata));
    StructuredBuffer<uint> publicationFaces = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.publicationFaces));
    RWByteAddressBuffer lights = resolveUniform(ResourceHandle<RWByteAddressBuffer>(push.lights));
    RWStructuredBuffer<uint> budget = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.budgetDiagnostics));
    for (uint face = 0u; face < push.faceCount; ++face) {
        uint entry = publicationFaces[face] / 6u;
        lights.Store(64u + entry * 64u + 24u, 0u);
    }
    uint capacity = metadata[0].y;
    uint available = capacity - push.faceCount;
    uint equalFine = push.faceCount != 0u ? available / push.faceCount : 0u;
    uint equalRemainder = push.faceCount != 0u ? available % push.faceCount : 0u;
    uint allocated = 0u, newFine = 0u, reusedFine = 0u;
    for (uint face = 0u; face < push.faceCount; ++face) {
        ShadowPush job = jobs[face];
        StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(job.statistics));
        uint publication = publicationFaces[face];
        uint grant = metadata[1u + face].x + 1u;
        uint requested = statistics[0];
        uint target = requested;
        uint offset = 8u + publication * 8u;
        budget[offset] = 1u;
        budget[offset + 1u] = requested;
        budget[offset + 2u] = target;
        budget[offset + 3u] = grant;
        budget[offset + 4u] = 1u + min(target, equalFine + uint(face < equalRemainder));
        budget[offset + 5u] = 0u;
        budget[offset + 6u] = statistics[2];
        budget[offset + 7u] = push.frameIndex;
        uint entryBudgetOffset = 64u + (publication / 6u) * 64u + 24u;
        lights.Store(entryBudgetOffset, lights.Load(entryBudgetOffset) + grant);
        allocated += grant;
        newFine += statistics[20];
        reusedFine += statistics[17];
    }
    budget[0] = 2u;
    budget[3] = push.faceCount;
    budget[5] = allocated;
    budget[6] = newFine;
    budget[7] = reusedFine;
}
