"""Small, paged queries intended for an agent context window."""
from __future__ import annotations

import subprocess

from .Bundle import paginate
from .Common import Problem, available, decode, encode, integer, require
from .Images import rect

LIVE_READ = ("hello", "schema", "frame.latest", "rg.describe", "rg.trace", "object.get", "eval",
             "jobs.get", "watch.list", "watch.get", "settings.list", "settings.get", "camera.get", "playback.state",
             "shader.sites", "shader.capabilities", "perf.capabilities")
LIVE_WRITE = ("playback.pause", "playback.step", "playback.resume", "settings.set", "camera.set",
              "transaction.begin", "transaction.rollback", "transaction.commit", "history.reset",
              "capture.batch", "gpu.probe", "watch.create", "watch.cancel", "watch.delete", "jobs.cancel", "shader.watch")


def live(ctl, pid, session, method, params=None):
    require(method in LIVE_READ + LIVE_WRITE, "Unsupported live method")
    require(isinstance(params, (dict, type(None))), "Expected a params object")
    integer(pid, "pid", 1, 2**32 - 1)
    require(session and len(session) <= 128 and session.isalnum(), "Expected the engine session from hello")
    command = [str(ctl), "--pid", str(pid), "--session", session, "--json", "call", method, encode(params or {})]
    reply = subprocess.run(command, timeout=12, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    response = decode(reply.stdout, wire=True)
    if response.get("status") != "ok":
        error = response["error"]
        raise Problem(error["code"], error["message"])
    require(reply.returncode == 0, "metallicctl failed", "TransportError")
    return {"method": method, "result": response["result"]}


def compact(bundle, row):
    stamp = row.get("evidence", {})
    timing = row["timing"]
    resolved = row["timingResolved"] and not timing["overflow"]
    return {"frame": row["frame"], "time": row["time"], "ordinal": row["ordinal"],
            "execution": stamp.get("execution"), "graphGeneration": stamp.get("generation"),
            "timingExecution": timing["executionId"], "profilingGeneration": timing["graphGeneration"],
            "retained": row["frame"] in bundle.saved, "captures": len(row.get("captures", ())),
            "gpuMs": timing["gpuMs"] if resolved else None, "graphCpuMs": timing["cpuMs"],
            "renderWallMs": row.get("renderWallMs"), "validationErrors": row.get("validationErrors"),
            "meanLuma": row.get("meanLuma"), "lumaDelta": row.get("lumaDelta"),
            "cutSerial": row["cutSerial"], "changes": row["changes"]}


def frames(bundle, offset=0, limit=32):
    integer(offset, "offset")
    integer(limit, "limit", 1, 256)
    page = paginate(bundle.rows, offset, limit)
    page["items"] = [compact(bundle, row) for row in page["items"]]
    return page


def frame(bundle, frame):
    row = bundle.frame(frame)
    return {**compact(bundle, row), "evidence": row.get("evidence"), "camera": row["camera"],
            "passes": [{k: v for k, v in node.items() if k != "sections"} for node in row["timing"]["nodes"]],
            "artifacts": [a.description() for a in bundle.artifacts(frame)],
            "probes": [c["probes"] for c in row.get("captures", []) if c.get("probes")],
            "observations": row.get("observations", []), "observerCost": row.get("debug")}


def settings(bundle, prefix="", offset=0, limit=32):
    return {"scope": "Initial values after case settings, before frame events", **paginate(
        [{"key": name, **meta} for name, meta in bundle.settings.items() if name.startswith(prefix)], offset, limit)}


def graph(bundle, frame, pass_name=None):
    data = bundle.graph(frame)
    nodes = [{k: n[k] for k in ("name", "type", "active", "id", "checkpoints", "declaredQueue") if k in n}
             for n in data["passes"] if pass_name is None or n["name"] == pass_name]
    available(nodes, "Requested pass is not present in the recorded graph")
    edges = [e for e in data["edges"] if pass_name is None or pass_name in (e["dstPass"], e["srcPass"])]
    return {"graph": data["name"], "generation": data["generation"], "passes": nodes, "edges": edges,
            "executionOrder": data["executionOrder"], "scope": "Declared dependencies. Query resources for actual boundaries."}


def plan(bundle, frame, resources, roi=None, at=None):
    """Generate replay requests from observed bindings, without guessing a layout or silently shrinking coverage."""
    require(isinstance(resources, list) and 0 < len(resources) <= 64 and len(set(resources)) == len(resources),
            "Request 1..64 unique texture IDs")
    grouped = {}
    for name in resources:
        candidates = []
        for point in bundle.checkpoints(frame):
            if name not in point["resources"]:
                continue
            if at and at != point["pass"] + "/" + point["checkpoint"]:
                continue
            desc = point["resources"][name]
            if desc.get("kind") == "texture" and desc["captureSupported"]:
                candidates.append((point, desc))
        available(candidates, f"No readable texture {name} on frame {frame}")
        if len(candidates) > 1:
            choices = list(dict.fromkeys(p["pass"] + "/" + p["checkpoint"] for p, _ in candidates))
            require(len(choices) > 1, f"Repeated checkpoint {choices[0]} for {name} cannot be selected uniquely")
            raise Problem("InvalidArgument", f"Multiple checkpoints for {name}. Choose --at from " + ", ".join(choices[:8]))
        point, desc = candidates[0]
        w, h = desc["width"], desc["height"]
        region = rect(roi) if roi is not None else (0, 0, w, h)
        x, y, dx, dy = region
        require(x + dx <= w and y + dy <= h, "ROI exceeds observed texture")
        key = point["pass"], point["checkpoint"]
        grouped.setdefault(key, []).append({"id": name, "roi": dict(zip(("x", "y", "width", "height"), region))})
    return {"captures": [{"frame": frame, "pass": key[0], "checkpoint": key[1], "resources": selections}
                         for key, selections in grouped.items()], "saveFrames": [frame]}


def validation(bundle, offset=0, limit=32):
    available(bundle.manifest["validation"], "Validation not requested")
    log = bundle.reference(bundle.manifest["validationLog"])
    interval_errors = sum(r.get("validationErrors") or 0 for r in bundle.warming + bundle.rows)
    errors = max(interval_errors, log.get("retainedErrors", 0))
    confirmed = bundle.manifest.get("synchronizationValidation", False)
    return {"status": "failed" if errors else "inconclusive" if log["dropped"] or not confirmed else "passed",
            "synchronizationValidation": confirmed,
            "errors": errors, "dropped": log["dropped"], "scope": "Arrival interval only. No inferred pass attribution.",
            **paginate(log["events"], offset, limit)}
