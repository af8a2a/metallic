"""Read, verify against a local manifest and index a LookDev run.

SHA-256 detects damaged or mixed files. It cannot authenticate the producer
of an untrusted manifest. Nothing here executes a captured path or command.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .Common import MIB, available, bounded, child, decode, digest, encode, file_digest, integer, require

IDENTITY = ("session", "graph", "generation", "execution")
BOUNDARY = (*IDENTITY, "pass", "checkpoint", "sample")


def check_identity(actual, expected, fields):
    require(all(actual.get(k) is not None and actual[k] == expected[k] for k in fields),
            f"Evidence mismatch for {', '.join(fields)}", "StaleHandle")


def checked(path, expected, maximum):
    data = bounded(path, maximum)
    require(digest(data) == expected, f"SHA-256 mismatch for {path.name}", "DigestMismatch")
    return data


@dataclass
class Artifact:
    directory: Path
    metadata: dict
    order: int

    @property
    def name(self):
        return self.metadata.get("id", self.metadata.get("name"))

    @property
    def stamp(self):
        return self.metadata["evidence"]

    @property
    def selection(self):
        """Logical resource and coverage, excluding process-local handles."""
        m = self.metadata
        region = m.get("roi", {})
        coverage = [m.get(k) for k in ("kind", "layoutHash", "width", "height", "depth", "slice", "sliceCount",
                                      "elementOffset", "elementCount", "bytes")]
        coverage += [m["layout"]["name"], *(region.get(k) for k in ("x", "y", "width", "height"))]
        return self.name, self.stamp["pass"], self.stamp["checkpoint"], encode(coverage)

    def read(self):
        meta = self.metadata
        length = integer(meta["bytes"], "artifact bytes", 0, 128 * MIB)
        path = child(self.directory, meta["file"])
        data = checked(path, meta["sha256"], length)
        require(len(data) == length, f"Truncated artifact {self.name}", "InvalidFile")
        return data

    def description(self):
        m = self.metadata
        return {"resource": self.name, "pass": self.stamp["pass"], "checkpoint": self.stamp["checkpoint"],
                "sample": self.stamp["sample"], "order": self.order, "kind": m["kind"],
                "layout": m["layout"]["name"], "bytes": m["bytes"], "completeCoverage": m.get("completeCoverage"),
                **{k: m[k] for k in ("width", "height", "roi", "slice", "sliceCount", "elementOffset", "elementCount",
                                    "capacity", "allocation", "contentVersion", "encoding") if k in m},
                "binding": m.get("visibility")}


class Bundle:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        manifest = decode(bounded(child(self.path, "manifest.json"), 4 * MIB))
        require(manifest["schema"] == "metallic.debug-bundle.v1" and manifest["status"] == "complete",
                "Expected a complete metallic.debug-bundle.v1 directory", "InvalidBundle")
        self.manifest = manifest
        self.case = decode(checked(child(self.path, "case.json"), manifest["caseSha256"], 4 * MIB))
        self.count = integer(manifest["frames"], "frames", 1, 1_000_000)
        self.warmup = integer(manifest["warmup"], "warmup", 0, 1_000_000)
        self.width, self.height = manifest["resolution"]
        integer(self.width, "width", 64, 7680)
        integer(self.height, "height", 64, 4320)
        integer(manifest["fps"], "fps", 1, 240)
        require(manifest["mode"] in ("diagnostic", "benchmark") and self.case["version"] == 1 and
                self.count <= self.case["frames"] and
                all(self.case[k] == manifest[k] for k in ("sample", "warmup", "resolution", "fps", "mode", "clock")),
                "Manifest and case disagree", "InvalidBundle")
        self.benchmark = manifest["mode"] == "benchmark"
        require(manifest["performanceEligible"] is self.benchmark, "Inconsistent mode", "InvalidBundle")
        self.rows = []
        self.warming = []
        self._cache = {}
        self._read_frames()
        self.saved = self._retained()
        self.settings = self.reference(manifest["settings"])

    def _read_frames(self):
        chain = b""
        path = child(self.path, "frames.jsonl")
        require(path.is_file() and path.stat().st_size <= 192 * MIB, "Frame index exceeds reader budget", "BudgetExceeded")
        previous = -1
        with path.open("rb") as stream:
            for ordinal in range(self.count + self.warmup):
                line = stream.readline(4 * MIB)
                require(line.endswith(b"\n"), f"Missing or oversized frame row {ordinal}", "InvalidBundle")
                chain = digest(chain + line).encode("ascii")
                row = decode(line)
                frame = ordinal - self.warmup if ordinal >= self.warmup else None
                require(row["ordinal"] == ordinal and row["frame"] == frame, "Discontinuous frame index", "InvalidBundle")
                timing = row["timing"]
                execution = integer(timing["executionId"], "timing.executionId")
                require(execution > previous, "Nonmonotonic execution IDs", "InvalidBundle")
                previous = execution
                if self.benchmark:
                    require(not any(k in row for k in ("evidence", "debug", "thumbnail", "captures", "losslessSha256")),
                            "Benchmark includes diagnostic data", "InvalidBundle")
                else:
                    evidence = row["evidence"]
                    # Profiling generations and debug graph generations advance independently.
                    # The execution ID joins them. Verify the debug generation against its own graph.
                    require(evidence["session"] == self.manifest["session"] and evidence["provenance"]["renderFrame"] == execution and
                            evidence["provenance"]["completion"] == "Ready", "Frame/timing mismatch", "StaleHandle")
                if frame is None:
                    self.warming.append(row)
                else:
                    require(abs(row["time"] - frame / self.manifest["fps"]) < 1e-9, "Frame/time mismatch", "InvalidBundle")
                    self.rows.append(row)
            require(not stream.read(1), "Unexpected frame rows", "InvalidBundle")
        require(chain.decode() == self.manifest["frameChainSha256"], "Frame chain mismatch", "DigestMismatch")

    def _retained(self):
        trigger = self.manifest.get("trigger")
        first, last = 0, -1
        if trigger and trigger["state"] == "triggered":
            first = integer(trigger["first"], "trigger.first", 0, self.count - 1)
            last = integer(trigger["last"], "trigger.last", first, self.count - 1)
            integer(trigger["frame"], "trigger.frame", first, last)
        result = set()
        for i, row in enumerate(self.rows):
            if row.get("retention") == "saved" or first <= i <= last:
                require("losslessSha256" in row, "Missing lossless frame digest", "InvalidBundle")
                result.add(i)
        planned = self.case.get("saveFrames", "none")
        if planned == "all":
            require(len(result) == self.count, "Missing requested frames", "InvalidBundle")
        elif isinstance(planned, list):
            require(all(i in result for i in planned if i < self.count), "Missing selected frames", "InvalidBundle")
        return result

    def reference(self, ref):
        key = ref["path"], ref["sha256"]
        if key not in self._cache:
            data = checked(child(self.path, key[0]), key[1], 32 * MIB)
            if len(self._cache) >= 32:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = decode(data)
        return self._cache[key]

    def frame(self, index):
        return self.rows[integer(index, "frame", 0, self.count - 1)]

    def graph(self, index):
        available(not self.benchmark, "Benchmark mode has no debug graph")
        row = self.frame(index)
        graph = self.reference(row["graph"])
        require(graph["id"] == row["evidence"]["graph"] and graph["generation"] == row["evidence"]["generation"],
                "Graph mismatch", "StaleHandle")
        return graph

    def checkpoints(self, index):
        available(not self.benchmark, "Benchmark mode has no resource inventory")
        return self.reference(self.frame(index)["resources"])["checkpoints"]

    def captures(self, index):
        row = self.frame(index)
        for ref in row.get("captures", ()):
            path = child(self.path, ref["path"])
            capture = decode(checked(path, ref["sha256"], 64 * MIB), wire=True)
            require(capture["version"] == 1, "Unsupported capture version")
            stamp = capture["evidence"]
            check_identity(stamp, row["evidence"], IDENTITY)
            check_identity(stamp, ref, ("pass", "checkpoint"))
            yield path.parent, capture

    def artifacts(self, index):
        items = []
        for directory, capture in self.captures(index):
            stamp = capture["evidence"]
            positions = [i for i, node in enumerate(self.checkpoints(index)) if
                         node["pass"] == stamp["pass"] and node["checkpoint"] == stamp["checkpoint"]]
            require(positions, "Captured checkpoint not observed", "StaleHandle")
            for i, meta in enumerate(capture["artifacts"]):
                require(meta["file"] == f"{i}.bin" and meta["index"] == i, "Artifact index mismatch")
                check_identity(meta["evidence"], stamp, BOUNDARY)
                items.append(Artifact(directory, meta, positions[0]))
        return sorted(items, key=lambda a: (a.stamp["sample"], a.metadata["index"]))

    def selections(self, frame):
        """Group matching regions without process-local allocation or job IDs."""
        groups = defaultdict(list)
        for item in self.artifacts(frame):
            groups[item.selection].append(item)
        return groups

    def artifact(self, frame, resource, at=None):
        matches = [a for a in self.artifacts(frame) if a.name == resource and
                   (not at or at == a.stamp["pass"] + "/" + a.stamp["checkpoint"])]
        available(matches, f"{resource} not captured on frame {frame}. Use resources then replay with captures.")
        require(len(matches) == 1, "Ambiguous resource. Select PASS/CHECKPOINT or capture once per checkpoint.")
        return matches[0]

    def pixels(self, frame, thumbnail=False):
        import numpy as np

        row = self.frame(frame)
        if thumbnail:
            available("thumbnail" in row, "No thumbnail available")
            ref = row["thumbnail"]
            step = (self.width + 159) // 160
            w, h = (self.width + step - 1) // step, (self.height + step - 1) // step
        else:
            available(frame in self.saved, f"Frame {frame} was not retained. Replay to this frame or set saveFrames.")
            ref = {"path": f"frames/{frame}.ppm", "sha256": row["losslessSha256"]}
            w, h = self.width, self.height
        header = f"P6\n{w} {h}\n255\n".encode("ascii")
        size = len(header) + w * h * 3
        raw = checked(child(self.path, ref["path"]), ref["sha256"], size)
        require(len(raw) == size and raw.startswith(header), "Unexpected PPM extent or encoding", "InvalidFile")
        return np.frombuffer(raw, dtype="u1", offset=len(header)).reshape(h, w, 3)

    def verify(self, movie=None):
        artifacts = 0
        if movie is not None:
            available(self.manifest.get("recordingSha256"), "No recorded movie digest in this bundle")
            require(Path(movie).is_file() and file_digest(movie) == self.manifest["recordingSha256"],
                    "Movie SHA-256 mismatch", "DigestMismatch")
        if not self.benchmark:
            for row in self.warming:
                graph = self.reference(row["graph"])
                require(graph["id"] == row["evidence"]["graph"] and graph["generation"] == row["evidence"]["generation"],
                        "Warmup graph mismatch", "StaleHandle")
                self.reference(row["resources"])
            for i in range(self.count):
                self.graph(i)
                self.checkpoints(i)
                self.pixels(i, thumbnail=True)
                if i in self.saved:
                    self.pixels(i)
                for artifact in self.artifacts(i):
                    artifact.read()
                    artifacts += 1
            if self.manifest["validation"]:
                self.reference(self.manifest["validationLog"])
        return {"status": "passed", "checked": {"frames": self.count, "warmup": self.warmup,
                "retained": len(self.saved), "artifacts": artifacts, "movie": movie is not None},
                "scope": "Bundle metadata, frame chain, referenced images, graphs, captures and any explicitly supplied movie."}

    def summary(self):
        return {"directory": str(self.path), **{k: self.manifest[k] for k in (
            "schema", "sample", "mode", "clock", "graph", "resolution", "warmup", "frames", "fps", "output",
            "trigger", "validation", "recording", "performanceEligible", "session")},
            "retained": len(self.saved), "settings": len(self.settings),
            "jobs": sum(len(r.get("captures", ())) for r in self.rows),
            "resolvedTimings": sum(r["timingResolved"] and not r["timing"]["overflow"] and
                                   r["timing"]["gpuMs"] is not None for r in self.rows)}

    def resources(self, frame, prefix="", pass_name=None, checkpoint=None, offset=0, limit=64):
        pages = []
        for i, point in enumerate(self.checkpoints(frame)):
            if pass_name and point["pass"] != pass_name or checkpoint and point["checkpoint"] != checkpoint:
                continue
            for key, meta in point["resources"].items():
                if key.startswith(prefix):
                    pages.append({"order": i, "resource": key, "pass": point["pass"],
                                  "checkpoint": point["checkpoint"], "declared": point["declared"], **meta})
        return paginate(pages, offset, limit)


def paginate(entries, offset=0, limit=64):
    integer(offset, "offset")
    integer(limit, "limit", 1, 256)
    return {"total": len(entries), "offset": offset, "items": entries[offset:offset + limit],
            "next": offset + limit if offset + limit < len(entries) else None}
