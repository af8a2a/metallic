"""Verify Full Zorah cook coverage against glTF metadata without reading payloads.

Checks exact accessor/material geometry deduplication, per-geometry LOD0 triangle
counts, hierarchical scene and GPU-instance counts, terminal root cost by material set, and completed
file evidence. Binary payload/topology validation is required from the cooker;
this script does not independently decode geometry or instance transforms.
Missing evidence produces an incomplete report and a nonzero exit status.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


class MissingEvidence(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid {label}: {value!r}")
    return value


def indexed(values, index, label):
    integer(index, label)
    require(index < len(values), f"Out-of-range {label}: {index}")
    return values[index]


def geometry_key(primitive, share_materials=False):
    # Matches gltfGeometryKey, including defaults used by tinygltf. All
    # attributes participate, even those not currently encoded in meshlets.
    key = {"mode": primitive.get("mode", 4), "indices": primitive.get("indices", -1),
           "attributes": primitive.get("attributes", {}), "targets": primitive.get("targets", [])}
    if not share_materials:
        key["material"] = primitive.get("material", -1)
    return json.dumps(key, sort_keys=True)


def source_coverage(root, share_materials=False):
    accessors, meshes, nodes = (root[key] for key in ("accessors", "meshes", "nodes"))
    geometries, keys, mesh_geometry_ids = [], {}, []
    source_primitive = 0
    for mesh_index, mesh in enumerate(meshes):
        geometry_ids = []
        for primitive_index, primitive in enumerate(mesh["primitives"]):
            label = f"mesh {mesh_index}, primitive {primitive_index}"
            require(primitive.get("mode", 4) == 4, f"{label}: expected triangle geometry")
            require(not primitive.get("targets"), f"{label}: morph targets are not supported by the static cooker")
            attributes = primitive["attributes"]
            for semantic, accessor_id in attributes.items():
                indexed(accessors, accessor_id, f"{label} {semantic} accessor")
            position = indexed(accessors, attributes["POSITION"], f"{label} POSITION")
            vertices = integer(position["count"], f"{label} vertex count", 1)
            require(position["type"] == "VEC3", f"{label}: POSITION must be VEC3")
            if primitive.get("indices", -1) >= 0:
                indices = indexed(accessors, primitive["indices"], f"{label} indices")
                require(indices["type"] == "SCALAR", f"{label}: indices must be SCALAR")
                index_count = integer(indices["count"], f"{label} index count", 1)
            else:
                index_count = vertices
            require(index_count % 3 == 0, f"{label}: incomplete triangle")
            key = geometry_key(primitive, share_materials)
            if key not in keys:
                keys[key] = len(geometries)
                geometries.append({"primitive": len(geometries), "sourcePrimitive": source_primitive,
                                   "mesh": mesh_index, "meshPrimitive": primitive_index,
                                   "sourceAliases": [], "vertices": vertices,
                                   "lod0Triangles": index_count // 3,
                                   "material": max(primitive.get("material", -1), 0), "instances": 0,
                                   "instanceMaterials": {}})
            geometry_id = keys[key]
            geometries[geometry_id]["sourceAliases"].append(source_primitive)
            geometry_ids.append(geometry_id)
            source_primitive += 1
        mesh_geometry_ids.append(geometry_ids)

    def instance_count(node, node_id):
        extension = node.get("extensions", {}).get("EXT_mesh_gpu_instancing")
        if extension is None:
            return 1
        require("mesh" in node and "skin" not in node and "weights" not in node,
                f"Node {node_id}: GPU instancing requires a static mesh")
        attributes = extension["attributes"]
        require(isinstance(attributes, dict) and attributes, f"Node {node_id}: empty instance attributes")
        counts = set()
        for semantic, accessor_id in attributes.items():
            require(semantic in ("TRANSLATION", "ROTATION", "SCALE"),
                    f"Node {node_id}: unsupported instance attribute {semantic}")
            accessor = indexed(accessors, accessor_id, f"node {node_id} instance accessor")
            require(accessor["type"] == ("VEC4" if semantic == "ROTATION" else "VEC3"),
                    f"Node {node_id}: invalid {semantic} accessor type")
            counts.add(integer(accessor["count"], f"node {node_id} instance count", 1))
        require(len(counts) == 1, f"Node {node_id}: inconsistent instance accessor counts")
        return counts.pop()

    # The builder expands GPU instances into mesh-only children and appends the
    # original children once. Instance multiplicity never propagates to them.
    # Count every traversal occurrence (including shared nodes), detect cycles.
    scene_id = root.get("scene", 0)
    if scene_id == -1:
        scene_id = 0
    scene = indexed(root["scenes"], scene_id, "default scene")
    stack = [(node, False) for node in reversed(scene.get("nodes", []))]
    active, visited = set(), set()
    node_visits = extension_visits = mesh_instances = 0
    while stack:
        node_id, leaving = stack.pop()
        if leaving:
            active.remove(node_id)
            continue
        node = indexed(nodes, node_id, "scene node")
        require(node_id not in active, f"Cycle in selected scene at node {node_id}")
        active.add(node_id)
        visited.add(node_id)
        node_visits += 1
        stack.append((node_id, True))
        count = instance_count(node, node_id)
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            extension_visits += 1
        if "mesh" in node:
            geometry_ids = indexed(mesh_geometry_ids, node["mesh"], f"node {node_id} mesh")
            mesh_instances += count
            source_mesh = meshes[node["mesh"]]
            for primitive_index, geometry_id in enumerate(geometry_ids):
                geometries[geometry_id]["instances"] += count
                material = str(max(source_mesh["primitives"][primitive_index].get("material", -1), 0))
                histogram = geometries[geometry_id]["instanceMaterials"]
                histogram[material] = histogram.get(material, 0) + count
        stack.extend((child, False) for child in reversed(node.get("children", [])))

    return {"sourcePrimitiveCount": source_primitive, "geometryCount": len(geometries),
            "materialIndependentGeometry": share_materials,
            "instanceCount": sum(g["instances"] for g in geometries),
            "sourceTriangles": sum(g["lod0Triangles"] for g in geometries),
            "instancedSourceTriangles": sum(g["lod0Triangles"] * g["instances"] for g in geometries),
            "selectedScene": scene_id, "selectedSceneNodes": len(visited), "nodeVisits": node_visits,
            "gpuInstancingNodeVisits": extension_visits, "meshInstances": mesh_instances,
            "geometryMappings": geometries}


def root_footprint(coverage, report):
    """Charge each physical geometry once to its set of instantiated materials."""
    audit = report["rootCutAudit"]
    by_material_set = {}
    shared_bytes = shared_primitives = 0
    for row in audit["primitivesByRootBytes"]:
        primitive = row["primitive"]
        # The representative glTF material need not be the only binding, or
        # even have an instance in the selected scene.
        histogram = coverage["geometryMappings"][primitive]["instanceMaterials"]
        materials = tuple(sorted(int(material) for material in histogram))
        require(materials and sum(histogram.values()) == row["instances"],
                f"Primitive {primitive}: missing root material bindings")
        if len(materials) > 1:
            shared_bytes += row["rootBytes"]
            shared_primitives += 1
        group = by_material_set.setdefault(materials, {
            "materials": list(materials), "instances": 0, "rootBytes": 0, "rootPages": 0,
            "rootClusters": 0, "rootTriangles": 0, "primitives": []})
        for field in ("instances", "rootBytes", "rootPages", "rootClusters", "rootTriangles"):
            group[field] += row[field]
        group["primitives"].append(primitive)
    ranked = sorted(by_material_set.values(), key=lambda group: (-group["rootBytes"], group["materials"]))
    for field in ("rootBytes", "rootPages", "rootClusters", "rootTriangles"):
        require(sum(row[field] for row in ranked) == audit[field], f"Material totals disagree on {field}")
    if "terminalPageBytesAligned256" in report:
        require(integer(report["terminalPageBytesAligned256"], "terminal page bytes", 1) == audit["rootBytes"],
                "Terminal page and primitive byte totals differ")
    if "compactShadingAttributes" in report:
        require(type(report["compactShadingAttributes"]) is bool, "Invalid compact shading flag")
    return {"scope": "unique terminal geometry with 256-byte page alignment, excluding CLAS and textures",
            "compactShadingAttributes": report.get("compactShadingAttributes"),
            "rootBytes": audit["rootBytes"], "rootPages": audit["rootPages"],
            "rootClusters": audit["rootClusters"], "rootTriangles": audit["rootTriangles"],
            "exclusiveBytes": audit["rootBytes"] - shared_bytes, "sharedBytes": shared_bytes,
            "sharedPrimitives": shared_primitives, "materialSetsByRootBytes": ranked}


def verify_metadata(coverage, report):
    expected = coverage["geometryMappings"]
    count = len(expected)
    require(report["primitives"] == count, "Cooked primitive count differs from source deduplication")
    geometries = report["geometries"]
    require(len(geometries) == count, "Geometry table coverage mismatch")
    require(Counter(g["primitive"] for g in geometries) == Counter(range(count)),
            "Duplicate, missing or invalid cooked primitive IDs")
    by_id = {g["primitive"]: g for g in geometries}
    for primitive_id, geometry in by_id.items():
        source = expected[primitive_id]
        for field in ("sourcePrimitive", "instances"):
            require(geometry[field] == source[field], f"Primitive {primitive_id}: {field} mismatch")
        if coverage["materialIndependentGeometry"]:
            histogram = geometry["instanceMaterials"]
            require(isinstance(histogram, dict) and all(type(n) is int for n in histogram.values()) and
                    histogram == source["instanceMaterials"],
                    f"Primitive {primitive_id}: instance material bindings mismatch")
        require(0 < geometry["terminalGroups"] <= geometry["groups"],
                f"Primitive {primitive_id}: empty/invalid terminal groups")
        require(geometry["levels"] > 0, f"Primitive {primitive_id}: no LOD levels")
    require(report["instances"] == coverage["instanceCount"], "Total instance count mismatch")
    require(report["levels"]["0"]["triangles"] == coverage["sourceTriangles"],
            "Total LOD0 triangles differ from deduplicated source")
    require(sum(g["groups"] for g in geometries) == report["groups"], "Group total mismatch")
    pages = integer(report["pages"], "page count", 1)
    terminal_pages = report["terminalPages"]
    require(terminal_pages and len(set(terminal_pages)) == len(terminal_pages) == report["terminalPageCount"],
            "Empty or duplicate terminal page set")
    require(all(type(page) is int and 0 <= page < pages for page in terminal_pages),
            "Terminal page index out of range")
    require(sum(g["terminalGroups"] for g in geometries) == len(terminal_pages),
            "Terminal group/page total mismatch")

    audit = report["rootCutAudit"]
    roots = audit["primitivesByRootBytes"]
    if {r["primitive"] for r in roots} != set(range(count)):
        raise MissingEvidence("Per-geometry root audit/LOD0 counts are incomplete (including uninstantiated geometries)")
    require(len(roots) == count, "Duplicate primitive in root cut audit")
    for row in roots:
        primitive_id = row["primitive"]
        source = expected[primitive_id]
        for field in ("sourcePrimitive", "instances", "lod0Triangles", "material"):
            require(row[field] == source[field], f"Root audit primitive {primitive_id}: {field} mismatch")
        require(row["rootPages"] == by_id[primitive_id]["terminalGroups"],
                f"Primitive {primitive_id}: root page count mismatch")
        for field in ("rootPages", "rootClusters", "rootTriangles", "rootBytes"):
            integer(row[field], f"primitive {primitive_id} {field}", 1)
        require(row["rootBytes"] % 256 == 0 and row["rootBytes"] >= 256 * row["rootPages"],
                f"Primitive {primitive_id}: invalid aligned root bytes")
    require(sum(r["rootPages"] for r in roots) == audit["rootPages"] == len(terminal_pages),
            "Root audit page total mismatch")
    require(sum(r["rootClusters"] for r in roots) == audit["rootClusters"], "Root cluster total mismatch")
    require(sum(r["rootTriangles"] for r in roots) == audit["rootTriangles"], "Root triangle total mismatch")
    require(sum(r["rootBytes"] for r in roots) == audit["rootBytes"], "Root byte total mismatch")
    require(sum(r["rootPages"] * r["instances"] for r in roots) ==
            audit["rootInstanceGroups"] == report["terminalInstanceGroups"], "Instanced root group total mismatch")
    require(sum(r["rootClusters"] * r["instances"] for r in roots) ==
            audit["rootInstanceClusters"] == report["terminalInstanceClusters"], "Instanced root cluster total mismatch")


def completed_lod_events(paths):
    """Join chronological logs only where a resumed cook repeats identical geometry."""
    completed, inputs = [], []
    # These counters change when replaying the tail after the last durable checkpoint.
    measurements = {"buildSeconds", "decodeSeconds", "elapsedSeconds", "encodeAndCheckpointSeconds",
                    "peakPrivateBytes", "peakWorkingSetBytes", "privateBytes"}
    for path in paths:
        path = Path(path)
        digest = hashlib.sha256()
        start, previous, replayed = len(completed), None, 0
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                event = json.loads(line)
                label = f"{path.name} line {line_number}"
                require(isinstance(event, dict), f"{label}: invalid event")
                if event["phase"] != "complete":
                    continue
                count = integer(event["completedGeometries"], label, 1)
                require(count <= len(completed) + 1 and (previous is None or count == previous + 1),
                        f"{label}: duplicate or out-of-order completion")
                previous = count
                geometry = {k: v for k, v in event.items() if k not in measurements}
                if count <= start:
                    require(completed[count - 1] == geometry, f"{label}: checkpoint replay differs at {count}")
                    replayed += 1
                else:
                    completed.append(geometry)
        if start:
            require(len(completed) > start, f"{path.name}: resumed log did not advance the cook")
        inputs.append({"path": str(path.resolve()), "sha256": digest.hexdigest(),
                       "replayed": replayed, "added": len(completed) - start})
    return completed, inputs


def verify_lod_events(paths, coverage, report, footprint):
    """Match every root level against recorded simplification outcomes."""
    mappings = coverage["geometryMappings"]
    geometries = {g["primitive"]: g for g in report["geometries"]}
    roots = {r["primitive"]: r for r in report["rootCutAudit"]["primitivesByRootBytes"]}
    reasons = []
    events, inputs_by_file = completed_lod_events(paths if isinstance(paths, list) else [paths])
    for index, event in enumerate(events):
        label = f"Completed primitive {index}"
        require(index < len(mappings), f"{label}: unexpected extra completion")
        source, geometry, root = mappings[index], geometries[index], roots[index]
        for field, expected in (("sourcePrimitive", source["sourcePrimitive"]), ("mesh", source["mesh"]),
                                ("primitive", source["meshPrimitive"]), ("groups", geometry["groups"]),
                                ("triangles", source["lod0Triangles"])):
            require(integer(event[field], label) == expected, f"{label}: {field} mismatch")
        stats = event["lodDiagnostics"]
        require(integer(stats["sourceTriangles"], label) == source["lod0Triangles"],
                f"{label}: LOD input triangle count mismatch")
        levels = stats["depths"]
        require(isinstance(levels, list) and len(levels) == geometry["levels"],
                f"{label}: LOD depth count mismatch")
        counts = Counter(emptyResult=0, noReduction=0, singleCluster=0)
        totals = {}
        groups = 0
        for depth, level in enumerate(levels):
            require(integer(level["depth"], label) == depth, f"{label}: invalid depth order")
            inputs = integer(level["inputGroups"], label, 1)
            attempts = integer(level["simplificationAttempts"], label)
            terminal = integer(level["terminalGroups"], label)
            clusters = integer(level["terminalClusters"], label)
            triangles = integer(level["terminalTriangles"], label)
            empty = integer(level["emptyResultGroups"], label)
            stalled = integer(level["noReductionGroups"], label)
            groups += inputs
            # scene.cpp mergeLevel attempts every partition. finishRoot emits
            # one remaining cluster without running the simplifier.
            if attempts:
                require(attempts == inputs and terminal == empty + stalled <= attempts,
                        f"{label}: simplification outcome counts disagree")
                counts.update(emptyResult=empty, noReduction=stalled)
            else:
                require(depth + 1 == len(levels) and inputs == terminal == clusters == 1 and
                        empty == stalled == 0, f"{label}: invalid final single cluster")
                counts["singleCluster"] += 1
            if terminal:
                totals[str(depth)] = (terminal, clusters, triangles)
            else:
                require(clusters == triangles == 0, f"{label}: unexpected terminal data")
        require(groups == geometry["groups"], f"{label}: total input group count mismatch")
        actual = root["rootLevels"]
        require(isinstance(actual, dict) and set(actual) == set(totals), f"{label}: root levels mismatch")
        for depth, expected in totals.items():
            require(tuple(integer(actual[depth][field], label, 1) for field in ("pages", "clusters", "triangles"))
                    == expected, f"{label}: terminal counts differ at depth {depth}")
        for field, offset in (("rootPages", 0), ("rootClusters", 1), ("rootTriangles", 2)):
            require(sum(t[offset] for t in totals.values()) == root[field], f"{label}: {field} mismatch")
        reasons.append(counts)
    if len(reasons) != len(mappings):
        raise MissingEvidence(f"Only {len(reasons)} of {len(mappings)} complete LOD diagnostics")

    def aggregate(indices):
        total = Counter()
        for i in indices:
            total.update(reasons[i])
        return dict(total)

    for group in footprint["materialSetsByRootBytes"]:
        group["terminalGroupsByReason"] = aggregate(group["primitives"])
    return {"eventFiles": inputs_by_file,
            "scope": "groups by simplifier outcome, matched to source and terminal topology across cook invocations",
            "terminalGroupsByReason": aggregate(roots),
            "primitivesByRootBytes": [{"primitive": i, "sourcePrimitive": roots[i]["sourcePrimitive"],
                                       "rootBytes": roots[i]["rootBytes"], "terminalGroupsByReason": dict(reasons[i])}
                                      for i in sorted(roots, key=lambda i: (-roots[i]["rootBytes"], i))]}


def reference_size_comparison(actual_bytes, reference_bytes):
    require(reference_bytes > 0, "Reference cache is empty")
    minimum = (reference_bytes * 95 + 99) // 100
    maximum = reference_bytes * 105 // 100
    return {"referenceBytes": reference_bytes, "actualBytes": actual_bytes,
            "minimumBytes": minimum, "maximumBytes": maximum,
            "differencePercent": (actual_bytes / reference_bytes - 1) * 100,
            "withinFivePercent": minimum <= actual_bytes <= maximum}


def verify(source, manifest, expected_geometries=5408, expected_instances=43068, cook_revision=4,
           reference_cache=None, lod_events=None):
    source = Path(source).resolve(strict=True)
    manifest = Path(manifest).resolve(strict=True)
    source_bytes, manifest_bytes = source.read_bytes(), manifest.read_bytes()
    root, report = json.loads(source_bytes), json.loads(manifest_bytes)
    coverage = source_coverage(root, share_materials=cook_revision >= 4)
    result = {"status": "pending", "source": str(source), "manifest": str(manifest),
              "sourceGltfSha256": hashlib.sha256(source_bytes).hexdigest(),
              "manifestSha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "scope": "glTF metadata dedup representatives, LOD0 counts and aggregate per-geometry instances; "
                       "no payload, attribute, transform-value or image decoding",
              "expectedCookRevision": cook_revision, **coverage,
              "checks": {}, "failures": [], "missingEvidence": []}

    def check(name, operation):
        try:
            operation()
            result["checks"][name] = "passed"
        except (MissingEvidence, KeyError) as error:
            result["checks"][name] = "incomplete"
            message = f"Missing required report field {error}" if isinstance(error, KeyError) else str(error)
            result["missingEvidence"].append(f"{name}: {message}")
        except (ValueError, TypeError, OSError) as error:
            result["checks"][name] = "failed"
            result["failures"].append(f"{name}: {error}")

    def check_source():
        if not report.get("source"):
            raise MissingEvidence("Cook report does not bind a source path")
        require(Path(report["source"]).resolve() == source, "Manifest source path mismatch")

    def check_payloads():
        if report.get("payloadValidation") != "all-pages":
            raise MissingEvidence("Cook report does not attest all-page payload validation")

    def check_file():
        asset = Path(report["asset"]).resolve(strict=True)
        require(asset.is_file(), "Cook output is not a regular file")
        require(asset.stat().st_size == integer(report["fileBytes"], "fileBytes", 1), "Cook output file size mismatch")
        require(not Path(str(asset) + ".partial").exists(), "Partial checkpoint still exists")
        result["asset"] = str(asset)
        result["fileBytes"] = asset.stat().st_size
        result["meshoptTemporaryCacheRemoved"] = not Path(str(asset) + ".meshopt-cache").exists()

    check("expectedGeometryCount", lambda: require(coverage["geometryCount"] == expected_geometries,
                                                  f"Expected {expected_geometries} unique geometries; found {coverage['geometryCount']}"))
    check("expectedInstanceCount", lambda: require(coverage["instanceCount"] == expected_instances,
                                                  f"Expected {expected_instances} instances; found {coverage['instanceCount']}"))
    check("completedCook", lambda: require(report["status"] == "complete", "Cook report is not complete"))
    check("cookRevision", lambda: require(report["cookRevision"] == cook_revision, "Cook revision mismatch"))
    check("sourceBinding", check_source)
    check("allPagePayloadValidation", check_payloads)

    def check_coverage():
        verify_metadata(coverage, report)
        result["rootFootprint"] = root_footprint(coverage, report)

    check("geometryAndInstanceCoverage", check_coverage)
    check("completedFile", check_file)
    if lod_events is not None:
        def check_lod():
            if "rootFootprint" not in result:
                raise MissingEvidence("LOD matching requires verified geometry coverage")
            result["lodStopAudit"] = verify_lod_events(lod_events, coverage, report, result["rootFootprint"])
        check("lodStopCoverage", check_lod)
    if reference_cache is not None:
        def check_reference_size():
            reference = Path(reference_cache).resolve(strict=True)
            comparison = reference_size_comparison(Path(report["asset"]).stat().st_size, reference.stat().st_size)
            result["referenceCacheSize"] = {"path": str(reference), **comparison}
            require(comparison["withinFivePercent"], "Cache size differs from reference by more than five percent")
        check("referenceCacheSizeWithinFivePercent", check_reference_size)
    result["status"] = "failed" if result["failures"] else "incomplete" if result["missingEvidence"] else "verified"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Asset/ZorahFull/zorah_textured_public.v1.gltf"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-geometries", type=int, default=5408)
    parser.add_argument("--expected-instances", type=int, default=43068)
    parser.add_argument("--cook-revision", type=int, default=4)
    parser.add_argument("--reference-cache", type=Path, help="Require file size within plus or minus five percent")
    parser.add_argument("--lod-events", type=Path, action="append",
                        help="Verify --lod-diagnostics logs. Repeat in chronological order after checkpoint restarts.")
    args = parser.parse_args()
    try:
        result = verify(args.source, args.manifest, args.expected_geometries, args.expected_instances,
                        args.cook_revision, args.reference_cache, args.lod_events)
    except (ValueError, KeyError, TypeError, OSError) as error:
        result = {"status": "failed", "source": str(args.source), "manifest": str(args.manifest),
                  "failures": [str(error)], "missingEvidence": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['status']}: geometries={result.get('geometryCount', 'unknown')}, "
          f"instances={result.get('instanceCount', 'unknown')}; report={args.output}")
    for message in result["failures"] + result["missingEvidence"]:
        print(message, file=sys.stderr)
    return 0 if result["status"] == "verified" else 2 if result["status"] == "incomplete" else 1


if __name__ == "__main__":
    sys.exit(main())
