"""Numerical comparison of matching, lossless frame regions."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .Common import available, finite, integer, new_directory, require, write_json, write_new
from .Images import display, png, ramp, raster
from .Inspect import visible_delta

METRICS = ("mae", "rmse", "maxAbs", "badFraction", "psnr", "ssim")


def frame_match(a, b, index, allow_different=False):
    """Reject accidental comparisons between different views or timelines."""
    fields = ("sample", "scene", "hdri", "renderPath", "resolution", "warmup", "fps", "clock", "seed")
    differences = [k for k in fields if a.case.get(k) != b.case.get(k)]
    if a.manifest.get("scene") != b.manifest.get("scene") and "scene" not in differences:
        differences.append("scene")
    if a.manifest.get("inputs") != b.manifest.get("inputs"):
        differences.append("inputs")
    if a.frame(index)["camera"] != b.frame(index)["camera"]:
        differences.append("camera")
    if a.manifest["output"] != b.manifest["output"]:
        differences.append("output")
    available(not differences or allow_different, f"Unmatched frame {index}: {differences}", "UnmatchedCase")
    return differences


def localize(a, b, frame=None, top=16, allow_different=False):
    """Compare exact stored bytes in checkpoint order for one sampled frame."""
    integer(top, "top", 1, 256)
    available(not a.benchmark and not b.benchmark, "No diagnostic samples in benchmark mode")
    if frame is None:
        available(a.count == b.count, "Select one common frame for unequal durations", "UnmatchedCase")
        indices = range(a.count)
    else:
        indices = [integer(frame, "frame", 0, min(a.count, b.count) - 1)]
    first = None
    sampled = []
    for i in indices:
        frame_match(a, b, i, allow_different)
        left, right = a.frame(i), b.frame(i)
        different = bool(left.get("losslessSha256") and right.get("losslessSha256") and
                         left["losslessSha256"] != right["losslessSha256"])
        if different and first is None:
            first = i
        if left.get("captures") and right.get("captures"):
            sampled.append((i, different))
    if frame is None:
        candidates = [i for i, changed in sampled if changed or first is None]
        frame = candidates[0] if candidates else first if first is not None else 0
        # Skip sparse captures of unrelated, unchanged guides when looking
        # for the earliest sampled divergence. If only buffers differ,
        # surface the first one instead of an unchanged texture sample.
        first_raw = None
        for i in candidates:
            x, y = a.selections(i), b.selections(i)
            divergent = [x[k][0] for k in x.keys() & y.keys() if len(x[k]) == len(y[k]) == 1 and
                         x[k][0].metadata["sha256"] != y[k][0].metadata["sha256"]]
            if divergent and first_raw is None:
                first_raw = i
            if any(item.metadata["kind"] == "texture" and not item.name.endswith(".pathDiagnostics")
                   for item in divergent):
                frame = i
                break
        else:
            if first_raw is not None:
                frame = first_raw
    result = {"frame": frame, "firstImageMismatch": first, "jointlySampledFrames": len(sampled),
              "differentInputs": frame_match(a, b, frame, allow_different),
              "scope": "Exact bytes of matching regions at one frame. An observed divergence is not a root cause."}

    left, right = a.selections(frame), b.selections(frame)
    order = [[(s["pass"], s["checkpoint"]) for s in run.checkpoints(frame)] for run in (a, b)]
    rows, missing = [], []
    for key in sorted(left.keys() | right.keys()):
        name, owner, checkpoint, _ = key
        entry = {"resource": name, "at": owner + "/" + checkpoint}
        if len(left[key]) != 1 or len(right[key]) != 1:
            missing.append({**entry, "baselineSelections": len(left[key]), "candidateSelections": len(right[key])})
            continue
        x, y = left[key][0], right[key][0]
        x.read()
        y.read()
        if x.metadata["sha256"] != y.metadata["sha256"]:
            entry.update(visible_delta(a, b, frame, x, y))
        rows.append({**entry, "order": y.order, "kind": y.metadata["kind"],
                     "same": x.metadata["sha256"] == y.metadata["sha256"],
                     **{k: y.metadata[k] for k in ("roi", "slice", "sliceCount", "elementOffset", "elementCount")
                        if k in y.metadata}})
    rows.sort(key=lambda r: r["order"])
    changed = [r for r in rows if not r["same"]]
    textures = [r for r in changed if r["kind"] == "texture" and not r["resource"].endswith(".pathDiagnostics")]
    comparable = order[0] == order[1] and len(set(order[0])) == len(order[0])
    result.update(status="ok" if rows and comparable and (textures or first is None) else "inconclusive",
                  matchingOrder=comparable, compared=len(rows), different=len(changed),
                  firstTexture=textures[0] if textures and comparable else None,
                  matched=[r for r in rows if r["same"]][:top], changed=changed[:top],
                  unmatched=missing[:top], unmatchedCount=len(missing))
    if not rows:
        result["reason"] = "Replay both cases with matching resource selections on this frame"
    elif not comparable:
        result["reason"] = "Checkpoint order changed or a boundary was repeated"
    elif first is not None and not textures:
        result["reason"] = "Final images differ outside the observed texture samples"
    return result


def frame_indices(bundle, frames=None):
    if frames is None or frames == "all":
        return range(bundle.count)
    require(isinstance(frames, (list, tuple)) and frames, "Expected 'all' or a nonempty list of frames")
    result = [integer(i, "frame", 0, bundle.count - 1) for i in frames]
    require(len(set(result)) == len(result), "Duplicate frame")
    return sorted(result)


def ssim(a, b, peak):
    """Gaussian 11x11 window, sigma 1.5, population moments, reflected edges."""
    c1, c2 = (0.01 * peak)**2, (0.03 * peak)**2

    def blur(x):
        return gaussian_filter(x, sigma=1.5, radius=5, mode="reflect")

    result = 0.0
    for i in range(a.shape[2]):
        x, y = a[..., i], b[..., i]
        mx, my = blur(x), blur(y)
        vx = np.maximum(blur(x*x) - mx*mx, 0)
        vy = np.maximum(blur(y*y) - my*my, 0)
        cov = blur(x*y) - mx*my
        value = ((2*mx*my + c1) * (2*cov + c2)) / ((mx*mx + my*my + c1) * (vx + vy + c2))
        result += float(np.clip(value.mean(), -1, 1))
    return result / a.shape[2]


def bounds_of(mask, origin):
    if not mask.any():
        return None
    xs, ys = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
    return [int(xs[0] + origin[0]), int(ys[0] + origin[1]), int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)]


def metrics(left, right, tolerance=0, peak=1.0, channels="auto"):
    require(left.region == right.region and left.extent == right.extent and left.layer == right.layer,
            "Different image coverage. Pass an explicit common ROI.", "IncompleteCoverage")
    require(0 <= finite(tolerance, "tolerance") <= 1e100 and 1e-25 < finite(peak, "peak") < 1e40, "Invalid tolerance or peak")
    require(left.region[2] * left.region[3] <= 9_000_000, "Compare at most 9 MP per ROI", "BudgetExceeded")
    a, b = left.values(), right.values()
    if channels == "auto":
        a, b = a[..., :3], b[..., :3]
    elif channels != "all":
        require(channels in ("r", "g", "b", "a"), "Unknown channel")
        idx = "rgba".index(channels)
        a, b = a[..., idx:idx+1], b[..., idx:idx+1]
    require(a.shape == b.shape and a.shape[-1] > 0, "Unmatched channel coverage")
    a, b = a.astype(np.float64), b.astype(np.float64)
    valid = np.isfinite(a).all(axis=2) & np.isfinite(b).all(axis=2)
    diff = np.zeros_like(a)
    np.subtract(a, b, out=diff, where=valid[..., None])
    np.abs(diff, out=diff)
    maximum = diff.max(axis=-1)
    bad = (maximum > tolerance) | ~valid
    count = int(bad.sum())
    available_count = int(valid.sum())
    result = {"roi": left.region, "channels": int(a.shape[2]), "badPixels": count,
              "badFraction": count / bad.size, "bbox": bounds_of(bad, left.origin),
              "nonFinitePixels": int(bad.size - available_count), "finitePixels": available_count,
              "mae": None, "rmse": None, "maxAbs": None, "psnr": None, "ssim": None,
              "exact": bool(available_count == bad.size and not maximum.any())}
    if available_count:
        n = available_count * a.shape[-1]
        rmse = float(np.sqrt(np.sum(np.square(diff)) / n))
        result.update(rmse=rmse, mae=float(diff.sum() / n), maxAbs=float(maximum.max()))
        if available_count == bad.size:
            result["psnr"] = float(20 * np.log10(peak / rmse)) if rmse > 0 else None
            result["ssim"] = 1.0 if rmse == 0 else ssim(a, b, peak)
    if count:
        delta = np.where(valid, maximum, np.inf)
        y, x = np.unravel_index(np.argmax(delta), delta.shape)
        result["worstPixel"] = [int(x) + left.origin[0], int(y) + left.origin[1]]
    maximum[~valid] = np.nan
    return result, maximum


def heatmap(difference, scale):
    require(finite(scale, "heatmap scale") > 0, "Heatmap scale must be positive")
    invalid = ~np.isfinite(difference)
    colors = ramp(np.where(invalid, 0, difference / scale))
    colors[invalid] = (1, 0, 0.68)
    return np.rint(colors * 255).astype("u1")


def evaluate(result, limits):
    failures = []
    if result["nonFinitePixels"]:
        failures.append("nonFinitePixels")
    for name, threshold in limits.items():
        require(name in METRICS, f"Unknown image limit {name}")
        finite(threshold, name)
        if name == "badFraction":
            require(0 <= threshold <= 1, "badFraction must be in [0,1]")
        elif name == "ssim":
            require(-1 <= threshold <= 1, "SSIM must be in [-1,1]")
        elif name != "psnr":
            require(threshold >= 0, f"{name} must be nonnegative")
        if name == "psnr" and result["exact"]:  # Exact images have +infinity PSNR, encoded as null.
            continue
        value = result[name]
        if value is None or (value < threshold if name in ("psnr", "ssim") else value > threshold):
            failures.append(name)
    return failures


def compare(a, b, resource="final", frames=None, roi=None, at=None, layer=None, channels="auto",
            tolerance=0, peak=1.0, limits=None, output=None, scale=0.1, allow_different=False, top=8):
    integer(top, "top", 1, 256)
    if limits is None:
        limits = {"badFraction": 0}
    require(isinstance(limits, dict) and limits, "Use nonempty image limits")
    if frames in (None, "all"):
        available(a.count == b.count, "Unequal run lengths. Select explicit frames.", "UnmatchedCase")
    indices = frame_indices(a, frames)
    target = new_directory(output) if output else None
    rows = []
    worst_score = None
    differences = set()
    for index in indices:
        differences.update(frame_match(a, b, index, allow_different))
        left, right = [raster(bun, index, resource, at, layer, roi) for bun in (a, b)]
        stats, delta = metrics(left, right, tolerance, peak, channels)
        failures = evaluate(stats, limits)
        rows.append({"frame": index, "failures": failures, **stats})
        score = (bool(failures), stats["nonFinitePixels"], stats["rmse"] or 0, stats["maxAbs"] or 0)
        if target and (worst_score is None or score > worst_score):
            worst_score = score
            images = {"baseline": display(left), "candidate": display(right), "difference": heatmap(delta, scale)}
    failures = [r for r in rows if r["failures"]]
    ranked = sorted(rows, key=lambda r: (bool(r["failures"]), r["nonFinitePixels"], r["rmse"] or 0, r["maxAbs"] or 0),
                    reverse=True)
    report = {"status": "failed" if failures else "passed", "resource": resource, "frameCount": len(rows),
              "failedFrames": len(failures), "firstFailure": failures[0]["frame"] if failures else None,
              "worst": ranked[:top], "tolerance": tolerance, "limits": limits, "peak": peak,
              "channelSelection": channels, "differentInputs": sorted(differences),
              "note": "PSNR in dB is null for exact matches (+infinity) and invalid data. Non-finite pixels fail."}
    if target:
        report.update(directory=str(target), heatmapScale=scale, illustratedFrame=ranked[0]["frame"])
        for label, image in images.items():
            write_new(target / f"{label}.png", png(image))
        write_json(target / "comparison.json", {**report, "frames": rows})
    return report
