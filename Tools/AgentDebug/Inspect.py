"""Read-only pixel inspection and shader records for a single stamped execution."""
from __future__ import annotations

import math
import struct

import numpy as np

from .Bundle import BOUNDARY
from .Common import Problem, available, integer, require
from .Images import from_artifact, numbers

TYPES = {"u8": "B", "u16": "H", "u32": "I", "u64": "Q", "i8": "b", "i16": "h", "i32": "i",
         "i64": "q", "f16": "e", "f32": "f", "f64": "d"}


def decode_record(artifact, index, data=None):
    m = artifact.metadata
    require(m["kind"] == "buffer", "Expected a buffer")
    layout = m["layout"]
    stride = integer(layout["stride"], "stride", 1, 65536)
    count = integer(m["elementCount"], "element count", 1)
    local = integer(index, "index") - integer(m["elementOffset"], "element offset")
    available(0 <= local < count, f"Missing {artifact.name}[{index}]", "IncompleteCoverage")
    if data is None:
        data = artifact.read()
    require(count * stride == len(data), "Buffer coverage does not match byte length", "InvalidFile")
    row = {}
    for field in layout["fields"]:
        name, kind = field["name"], field["type"]
        require(kind in TYPES and name not in row, f"Unsupported or repeated field {name}", "LayoutMismatch")
        scalar = struct.Struct("<" + TYPES[kind])
        width = integer(field["bitWidth"], "bitWidth", 0, 32)
        shift = integer(field["bitOffset"], "bitOffset", 0, 31)
        offset = integer(field["offset"], "offset")
        components = integer(field["count"], "components", 1, 1024)
        require(offset + components * scalar.size <= stride and (not width or kind == "u32" and shift + width <= 32),
                "Field outside layout", "LayoutMismatch")
        values = []
        for j in range(components):
            value = scalar.unpack_from(data, local * stride + offset + j * scalar.size)[0]
            if width:
                value = ((value >> shift) & ((1 << width) - 1)) * integer(field["scale"], "scale", 1, 2**32 - 1)
            if not math.isfinite(value):
                value = str(value)
            if field["enumNames"]:
                value = {"value": value, "name": field["enumNames"].get(str(value), "Unknown")}
            values.append(value)
        row[name] = values[0] if components == 1 else values
    return row


def buffer(bundle, frame, resource, offset=None, limit=16, at=None):
    a = bundle.artifact(frame, resource, at)
    require(a.metadata["kind"] == "buffer", "Expected a captured buffer")
    integer(limit, "limit", 1, 128)
    first = a.metadata["elementOffset"]
    end = first + a.metadata["elementCount"]
    start = first if offset is None else integer(offset, "offset")
    available(first <= start < end, f"Requested element is outside [{first}, {end})", "IncompleteCoverage")
    raw = a.read()
    rows = [{"index": i, "fields": decode_record(a, i, raw)} for i in range(start, min(start + limit, end))]
    return {"coverage": a.description(), "records": rows, "next": start + limit if start + limit < end else None,
            "scope": "Storage only. A captured capacity is not a live record count."}


def same_sample(a, b):
    return all(a[k] == b[k] for k in BOUNDARY)


def visible_delta(a, b, frame, left, right):
    """Classify changes in a captured cluster range using its final visibility output.

    A slot not referenced here may still be relevant to other passes or frames.
    This evidence never relaxes the raw-byte equality check.
    """
    meta = left.metadata
    if meta["kind"] != "buffer" or meta["layout"]["name"] not in ("VisibleClusterRecord", "CompactStreamVisibleRecord"):
        return {}
    unknown = {"visibilityDelta": {"status": "inconclusive", "reason":
               "Requires identical full visibility outputs and a common slot range at the same checkpoint"}}
    if left.selection != right.selection or meta.get("visibleRecordBase", 0) != right.metadata.get("visibleRecordBase", 0):
        return unknown
    maps = []
    for bundle, records in ((a, left), (b, right)):
        matches = [item for item in bundle.artifacts(frame) if same_sample(item.stamp, records.stamp)
                   and item.name == records.stamp["pass"] + ".visibility"
                   and item.metadata["layout"]["name"] == "u32" and item.metadata.get("visibility") == "output"]
        if len(matches) != 1 or not matches[0].metadata.get("completeCoverage"):
            return unknown
        maps.append(matches[0])
    if maps[0].selection != maps[1].selection or maps[0].metadata["sha256"] != maps[1].metadata["sha256"]:
        return unknown
    image = from_artifact(maps[0])
    maps[1].read()
    if image.region != (0, 0, *image.extent) or maps[0].metadata["depth"] != 1:
        return unknown
    stride = integer(meta["layout"]["stride"], "stride", 1, 65536)
    size = integer(meta["elementCount"], "elementCount", 1)
    require(stride * size == meta["bytes"] and stride == right.metadata["layout"]["stride"],
            "Invalid visible record coverage", "LayoutMismatch")
    x, y = (np.frombuffer(item.read(), dtype="u1").reshape(size, stride) for item in (left, right))
    different = (x != y).any(axis=1)
    base = integer(meta.get("visibleRecordBase", 0), "visibleRecordBase", 0, 2**32 - 1)
    first = base + integer(meta["elementOffset"], "elementOffset", 0, 2**32 - 1)
    slots = np.unique(image.raw[..., 0] >> 7).astype(np.int64) - 1
    local = slots[(slots >= first) & (slots < first + size)] - first
    changed = local[different[local]]
    return {"visibilityDelta": {"status": "ok", "firstSlot": first, "slots": size,
            "changedSlots": int(different.sum()), "referencedSlots": int(local.size),
            "changedReferencedSlots": int(changed.size), "examples": (changed[:8] + first).tolist(),
            "scope": "Only references from this checkpoint's identical full visibility output within this range."}}


def visibility_link(bundle, frame, visibility, word, artifacts):
    """Only follow a slot referenced by a live pixel at the very same boundary."""
    encoded = word >> 7
    if not encoded:
        return {"status": "background"}
    slot = encoded - 1
    link = {"visibleIndex": slot, "triangleInCluster": word & 127, "status": "partial"}
    stamp = visibility.stamp
    peers = {a.name: a for a in artifacts if same_sample(a.stamp, stamp) and a.metadata["kind"] == "buffer"}

    def fetch(name, index, layout):
        available(name in peers, f"Need {name} at the same checkpoint")
        a = peers[name]
        require(a.metadata["layout"]["name"] == layout, f"Unexpected layout for {name}", "LayoutMismatch")
        return decode_record(a, index)

    try:
        candidates = []
        for a in peers.values():
            m = a.metadata
            if m["layout"]["name"] not in ("VisibleClusterRecord", "CompactStreamVisibleRecord"):
                continue
            local = slot - m.get("visibleRecordBase", 0)
            if m["elementOffset"] <= local < m["elementOffset"] + m["elementCount"]:
                candidates.append((a, local))
        available(len(candidates) == 1, "Need one matching visible cluster range at the visibility checkpoint")
        record, index = candidates[0]
        fields = decode_record(record, index)
        prefix = record.name.rsplit(".", 1)[0] + "."
        link.update(record=record.name, cluster=fields["clusterIndex"])
        if record.metadata["layout"]["name"] == "CompactStreamVisibleRecord":
            group_index = fields["groupIndexPlusOne"] - 1
            require(group_index >= 0, "Pixel references a cleared stream slot", "InvalidReference")
            link["rasterFlags"] = fields["rasterFlags"]
        else:
            source = (fields["flags"] >> 28) & 3
            available(source in (0, 1), "Unknown visible cluster source")
            group_index = fields["dataIndex"] if source == 1 else None
            instance = fields["instanceIndex"]
            if source == 0:
                link["geometryIndex"] = fields["dataIndex"]
        if group_index is not None:
            header = fetch(prefix + "activeHeader", 0, "MeshletStreamGPUActiveHeader")
            require(group_index < min(header["activeGroupCount"], header["activeGroupCapacity"]),
                    "Visible cluster is outside active groups", "InvalidReference")
            group = fetch(prefix + "activeGroups", group_index, "MeshletStreamGPUActiveGroup")
            require(fields["clusterIndex"] < group["clusterCount"], "Cluster index is outside active group", "InvalidReference")
            instance = group["gpuSceneInstanceIndex"]
            link.update(group=group_index, page=group["pageIndex"], materialIndex=group["materialIndex"],
                        lod=group["lodLevel"], primitiveIndex=group["primitiveIndex"],
                        activeGroups=header["activeGroupCount"], overflow=header["overflowCount"])
        available(instance != 0xffffffff, "Unmapped GPU scene instance")
        link["instanceIndex"] = instance
        scene = next((c["values"].get("gpuScene") for _, c in bundle.captures(frame)
                      if same_sample(c["evidence"], stamp)), None)
        available(scene and scene["available"], "GPU scene snapshot unavailable")
        hit = next((i for i in scene["instances"] if i["index"] == instance), None)
        available(hit, "Instance absent from the retained GPU scene")
        link["instance"] = hit
        link.setdefault("materialIndex", hit["materialIndex"])
        geometry = next((g for g in scene["geometries"] if g["index"] == hit["geometryIndex"]), None)
        available(geometry, "Geometry outside the retained GPU scene")
        require(geometry["generation"] == hit["geometryGeneration"], "Stale geometry generation", "StaleHandle")
        link.update(geometry=geometry, status="resolved")
    except Problem as exc:
        if exc.status != "inconclusive":
            raise
        link["missing"] = str(exc)
    return link


def pixel(bundle, frame, x, y, resource=None, at=None, layer=None):
    row = bundle.frame(frame)
    integer(x, "x")
    integer(y, "y")
    if resource == "final":
        require(not at and layer in (None, 0), "Final images have no checkpoint or slice selector")
    artifacts = [] if resource == "final" else bundle.artifacts(frame)
    history, gaps = [], []
    for a in artifacts:
        m = a.metadata
        if m["kind"] != "texture" or a.name.endswith(".pathDiagnostics"):
            continue
        if resource and resource != a.name or at and at != a.stamp["pass"] + "/" + a.stamp["checkpoint"]:
            continue
        if not resource and (m["width"], m["height"], m["depth"]) != (bundle.width, bundle.height, 1):
            gaps.append({"resource": a.name, "reason": "Different extent. Specify the resource and its coordinates."})
            continue
        try:
            image = from_artifact(a, layer).crop((x, y, 1, 1))
        except Problem as exc:
            if exc.status != "inconclusive":
                raise
            gaps.append({"resource": a.name, "reason": str(exc)})
            continue
        data = image.values()[0, 0]
        raw = image.raw[0, 0]
        entry = {**a.description(), "values": numbers(data), "storage": numbers(raw),
                 "bits": raw.tobytes().hex(), "finite": bool(np.isfinite(data).all())}
        if a.name == a.stamp["pass"] + ".visibility" and image.layout == "u32" and m.get("visibility") == "output":
            entry["visibility"] = visibility_link(bundle, frame, a, int(raw[0]), artifacts)
        history.append(entry)
    if (resource in (None, "final") and not at and layer in (None, 0)
            and frame in bundle.saved and x < bundle.width and y < bundle.height):
        final = bundle.pixels(frame)[y, x]
        history.append({"resource": "final", "layout": "RGB8", "values": numbers(final / 255.0),
                        "storage": final.tolist(), "finite": True})
    available(history, f"No matching coverage at ({x}, {y}): {gaps[:3]}")
    return {"frame": frame, "pixel": [x, y], "evidence": row["evidence"], "changes": row["changes"],
            "history": history, "gaps": gaps, "scope": "Observed checkpoint samples in execution order, not per-draw writes."}


def trace(bundle, frame, x, y, sample=0):
    # Share the existing CPU decoder with the BLAS diagnostics harness.
    import AnalyzeBLASPathDiagnostics as diagnostics

    selection = bundle.case.get("pathTrace")
    available(selection and [x, y] in selection["pixels"], "Pixel not selected in case.pathTrace.pixels")
    pixels, name = selection["pixels"], selection["pass"]
    target = pixels.index([x, y])
    asset = bundle.artifact(frame, name + ".pathDiagnostics")
    image = from_artifact(asset)
    require(image.layout == "RGBA32F" and image.region == (0, 0, diagnostics.WIDTH, diagnostics.SAMPLES * len(pixels)),
            "Expected a complete path diagnostic table", "LayoutMismatch")
    raw = image.raw.view("<u4")
    offset = target * diagnostics.SAMPLES
    count = integer(int(raw[offset, 4, 2]), "shader sample count", 1, diagnostics.SAMPLES)
    integer(sample, "sample", 0, count - 1)
    records = [diagnostics.decode_sample(raw[offset + s], target, s, pixels, count) for s in range(count)]
    mean = np.mean([r["finalRadiance"] for r in records], axis=0)
    data = records[sample]
    del data["rawUint32"]
    state = next((v["values"] for v in bundle.frame(frame)["observations"] if
                  v["pass"] == name and v["checkpoint"] == "PathSampling"), None)
    if state is not None:
        require(all(r["sampleFrame"] == state["sampleFrame"] and r["samples"] == state["samples"] and
                    r["maxDepth"] == state["maxDepth"] for r in records), "Shader and submission differ", "StaleHandle")
    result = {"frame": frame, "source": "OpenPBR shader", "evidence": asset.stamp,
              "submission": state, "sample": data, "meanRadiance": numbers(mean)}
    try:
        color = bundle.artifact(frame, name + ".color")
        require(same_sample(asset.stamp, color.stamp), "Color and path refer to different samples", "StaleHandle")
        rgb = from_artifact(color).crop((x, y, 1, 1)).values()[0, 0, :3]
        result["color"] = numbers(rgb)
        result["maxAbsoluteError"] = float(np.max(np.abs(mean - rgb))) if np.isfinite(rgb).all() else None
    except Problem as exc:
        if exc.status != "inconclusive":
            raise
        result["colorUnavailable"] = str(exc)
    return result
