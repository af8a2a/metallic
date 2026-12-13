"""Compare static and predictive Full RHI routes using matched feedback source poses."""

import argparse
import json
import math
from pathlib import Path


def require(condition, description):
    if not condition:
        raise ValueError(description)


def count(value):
    require(type(value) is int and value >= 0, f"Invalid counter {value!r}")
    return value


def read_run(report, predictive):
    route = report["route"]
    mode = "predictive" if predictive else "static"
    require(report["status"] == "passed" and route["prefetch"] == mode, f"Expected a passed {mode} route")
    (run,) = report["runs"]
    rows = run["route"]
    require(run["retired"] and len(rows) == count(route["poses"]) and rows, "Incomplete route")
    properties = report["properties"].copy()
    require(properties.pop("predictivePrefetch") is predictive, "Wrong graph prefetch mode")
    workload = {k: report[k] for k in ("source", "cache", "cook", "width", "height", "dlss",
                                      "validation", "switchFromMiniZorah")}
    workload.update(properties=properties, warmupFrames=count(route.get("warmupFrames", 0)),
                    binding=run["sceneBinding"], cameras=[row["camera"] for row in rows])

    # Each readback describes an earlier GPU submission. Repeated observations
    # are valid only when their feedback counters agree.
    sources, feedback = {}, {}
    gates = dict(memoryOnly=0, queueOnly=0, both=0, neither=0)
    gate = {(False, False): "neither", (False, True): "queueOnly",
            (True, False): "memoryOnly", (True, True): "both"}
    for pose, row in enumerate(rows):
        p = row["prefetch"]
        require(row["pose"] == pose and p["enabled"] is True and p["predictiveEnabled"] is predictive and
                row["lodTransitions"]["enabled"] is True, f"Invalid pose or disabled telemetry at {pose}")
        require(all(type(p[k]) is bool for k in ("queueBlocked", "memoryWatermarkBlocked", "forecastActive")) and
                (predictive or not p["forecastActive"]), f"Invalid prefetch flags at {pose}")
        key = (count(row["generation"]), count(row["frame"]))
        require(key[0] == rows[0]["generation"] and key not in sources, f"Invalid source frame {key}")
        sources[key] = pose
        gates[gate[p["memoryWatermarkBlocked"], p["queueBlocked"]]] += 1
        source = sources.get((key[0], count(row["feedbackFrame"])))
        if source is None:
            continue  # Warmup feedback has no corresponding route pose.
        attempts, dropped, limit = (count(p[k]) for k in ("gpuRequests", "gpuDropped", "gpuLimit"))
        issued = attempts - dropped
        require(0 <= issued <= limit, f"Invalid GPU quota at source pose {source}")
        sender = rows[source]["prefetch"]
        require(not issued or not (sender["queueBlocked"] or sender["memoryWatermarkBlocked"]),
                f"Blocked source pose {source} reported issued requests")
        lod = row["lodTransitions"]
        # The queue sets the feedback limit before the memory gate runs.
        denied = limit if sender["memoryWatermarkBlocked"] else 0
        sample = dict(attempts=attempts, dropped=dropped, issued=issued, quota=limit,
                      quotaBlockedByMemory=denied, unusedQuota=limit - issued - denied,
                      issuedOnForecast=issued if sender["forecastActive"] else 0,
                      blockedGroups=count(lod["ownPageBlockedGroups"]),
                      catchupClusters=count(lod["catchupSelectedClusters"]))
        require(feedback.setdefault(source, sample) == sample, f"Conflicting feedback for pose {source}")

    times = sorted(row["wallMilliseconds"] for row in rows)
    require(all(math.isfinite(t) and t > 0 for t in times), "Invalid wall time")
    cpu = dict(frames=len(rows), gates=gates, loadFailures=max(count(r["loadFailures"]) for r in rows))
    for percentile in (95, 99):
        cpu[f"p{percentile}Ms"] = times[math.ceil(len(times) * percentile / 100) - 1]
    for key in ("trackedDeviceLocalBytes", "heapUsageBytes", "geometryBytes"):
        cpu[key + "Peak"] = max(count(r[key]) for r in rows)
    for key in ("allocationFailures", "allocationPageLimit", "allocationByteLimit", "allocationFragmentation",
                "allocationEvictionSchedulingFailures", "allocationStorageFailures", "allocationAddressRangeOverflows",
                "requestOverflows", "demandQueueDeferrals", "clasRejectedPages"):
        cpu[key] = sum(count(r[key]) for r in rows)
    for key in ("memoryDeferrals", "queueDeferrals"):
        cpu[key] = sum(count(r["prefetch"][key]) for r in rows)
    for key in ("totalAdmitted", "totalUsed", "totalDeferred"):
        delta = count(rows[-1]["prefetch"][key]) - count(rows[0]["prefetch"][key])
        require(delta >= 0, f"Counter reset for {key}")
        cpu[key + "AfterPose0"] = delta
    return workload, feedback, cpu


def compare(static, predictive):
    a, af, ac = read_run(static, False)
    b, bf, bc = read_run(predictive, True)
    require(a == b, "Different workloads, warmup lengths or camera paths")
    common = sorted(af.keys() & bf.keys())
    require(common, "No common feedback source poses")

    def totals(samples):
        result = {k: sum(samples[i][k] for i in common) for k in samples[common[0]]}
        result["forecastIssuedPoses"] = [i for i in common if samples[i]["issuedOnForecast"]]
        return result

    return {"warmupFrames": a["warmupFrames"], "commonSourcePoses": common,
            "static": {"cpu": ac, "gpu": totals(af)}, "predictive": {"cpu": bc, "gpu": totals(bf)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("static", type=Path, help="Static ZorahFullFirstFrame.json")
    parser.add_argument("predictive", type=Path, help="Predictive ZorahFullFirstFrame.json")
    args = parser.parse_args()
    try:
        reports = [json.loads(p.read_bytes()) for p in (args.static, args.predictive)]
        print(json.dumps(compare(*reports), indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        parser.error(str(error))
