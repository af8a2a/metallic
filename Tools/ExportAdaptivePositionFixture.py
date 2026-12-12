"""Export v9 meshstream clusters for adaptive position admission.

Use the fixed-grid sample or complete small multi-LOD primitives. The
fixture contains primitive-local positions and triangle indices only.
"""

import argparse
from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path
import struct

from MeshletPositionInputs import PositionSource, require


def export_clusters(source, sample, primitive_count, output):
    require(source.header_digest == sample["headerSha256"], "asset header changed")
    require(source.directory_digest == sample["directorySha256"], "asset directory changed")
    pages = sample["sampledPages"]
    require(isinstance(pages, list) and pages and all(type(i) is int for i in pages)
            and pages == sorted(set(pages)), "invalid sample page selection")
    if primitive_count:
        selected, complete = source.complete_primitives(primitive_count)
    else:
        selected, complete = pages, []

    count = vertices = triangles = 0
    discarded_bits = Counter()
    sample_hash = hashlib.sha256()
    payload_hash = hashlib.sha256()
    sampled = set(pages)
    chosen = set(selected)
    output.write(b"POS8DOM1" + struct.pack("<Q", 0))
    for index, page in source.pages(sorted(sampled | chosen)):
        raw, header, stride = page.data, page.header, page.stride
        if index in sampled:
            sample_hash.update(struct.pack("<I", index))
            sample_hash.update(raw)
        if index not in chosen:
            continue
        if page.discarded_position_bits is not None:
            discarded_bits[page.discarded_position_bits] += 1
        payload_hash.update(struct.pack("<I", index))
        payload_hash.update(raw)
        for cluster, (vertex, n, first, faces) in enumerate(page.clusters):
            output.write(struct.pack("<QQIII", (index << 32) | cluster, header[5], header[7], n, faces * 3))
            for v in range(vertex, vertex + n):
                start = header[10] + v * stride
                output.write(raw[start:start + 12])
            start = header[11] + first
            indices = raw[start:start + faces * 3]
            output.write(struct.pack(f"<{len(indices)}I", *indices))
            count += 1
            vertices += n
            triangles += faces
    require(sample_hash.hexdigest() == sample["samplePayloadSha256"], "fixed-grid payload changed")
    output.seek(8)
    output.write(struct.pack("<Q", count))
    coverage = "All LODs of selected primitives" if complete else "Sampled pages only"
    if len(selected) == source.page_count:
        coverage = "All meshstream pages"
    return dict(headerSha256=source.header_digest, directorySha256=source.directory_digest,
                samplePayloadSha256=sample_hash.hexdigest(), selectedPayloadSha256=payload_hash.hexdigest(),
                pages=selected, completePrimitives=complete,
                referencePagesByDiscardedPositionBits=dict(discarded_bits),
                coordinateSpace="Primitive-local. Cross-primitive transform domains are not inferred.",
                coverage=coverage, totalPages=source.page_count,
                clusters=count, vertices=vertices, triangles=triangles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complete-primitives", type=int, default=0)
    parser.add_argument("--cooker", type=Path, help="Path to MetallicMeshletCook for Reference pages")
    args = parser.parse_args()
    if args.complete_primitives < 0:
        parser.error("--complete-primitives must be nonnegative")
    sample = json.loads(args.sample_report.read_text(encoding="utf-8"))
    asset = Path(sample["asset"])
    before = asset.stat()
    require((before.st_size, before.st_mtime_ns) == (sample["assetBytes"], sample["assetMtimeNs"]),
            "asset identity differs from fixed-grid report")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "Clusters.bin"
    with asset.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        with path.open("wb") as out:
            source = PositionSource(data, cooker=args.cooker, asset=asset, work=args.output)
            report = export_clusters(source, sample, args.complete_primitives, out)
    after = asset.stat()
    require((after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size),
            "asset changed during export")
    with path.open("rb") as file:
        report.update(asset=str(asset), assetBytes=before.st_size, assetMtimeNs=before.st_mtime_ns,
                      fixtureSha256=hashlib.file_digest(file, "sha256").hexdigest())
    (args.output / "Manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pages"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SystemExit(f"Cannot export adaptive fixture ({error})") from error
