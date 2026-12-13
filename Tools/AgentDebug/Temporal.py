"""Temporal diagnostics with explicit motion convention and validity masks."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .Common import available, finite, integer, new_directory, require, write_json, write_new
from .Compare import frame_match, heatmap
from .Images import display, linear_distance, png, raster


def luma(data):
    v = data.astype(np.float64, copy=False)
    if v.shape[2] == 1:
        return v[..., 0]
    require(v.shape[2] >= 3, "Temporal luma needs one channel or RGB")
    return v[..., :3] @ [0.2126, 0.7152, 0.0722]


def mapping(image, previous, vectors, units, jitter_delta=(0, 0)):
    require(image.extent == previous.extent, "Temporal frame extent changed")
    h, w = image.raw.shape[:2]
    require(h * w <= 9_000_000, "Use temporal analysis on at most 9 MP", "BudgetExceeded")
    y, x = np.indices((h, w), dtype=np.float64)
    x += image.origin[0] - previous.origin[0]
    y += image.origin[1] - previous.origin[1]
    if vectors is not None:
        require(vectors.extent == image.extent and vectors.region == image.region, "Motion vector coverage mismatch")
        v = vectors.values()
        require(v.shape[2] >= 2 and units in ("uv", "pixels"), "Expected XY motion in UV or pixel units")
        # Metallic's guide is unjittered current-to-previous UV displacement.
        x += v[..., 0].astype(np.float64) * (image.extent[0] if units == "uv" else 1)
        y += v[..., 1].astype(np.float64) * (image.extent[1] if units == "uv" else 1)
        x += jitter_delta[0]
        y += jitter_delta[1]
    valid = (x >= 0) & (x <= previous.raw.shape[1] - 1) & (y >= 0) & (y <= previous.raw.shape[0] - 1)
    coords = np.stack([np.where(valid, y, 0), np.where(valid, x, 0)])

    def warp(data, nearest=False):
        return map_coordinates(data, coords, order=0 if nearest else 1, prefilter=False, mode="nearest")

    return warp, valid


def temporal(bundle, resource="final", start=0, end=None, roi=None, motion=None, units="uv", depth=None,
             depth_tolerance=0.02, reference=None, max_residual=None, max_flicker=None, min_coverage=0.8,
             output=None, top=8, scale=0.1, at=None, depth_mode="auto"):
    end = bundle.count - 1 if end is None else end
    integer(start, "start", 0, bundle.count - 1)
    integer(end, "end", start, bundle.count - 1)
    integer(top, "top", 1, 256)
    require(end > start, "Select at least two frames")
    require(units in ("uv", "pixels") and finite(depth_tolerance, "depthTolerance") >= 0 and
            0 <= finite(min_coverage, "minCoverage") <= 1, "Invalid motion units, coverage or depth tolerance")
    for limit in (max_residual, max_flicker):
        if limit is not None:
            require(finite(limit, "limit") >= 0, "Negative temporal threshold")
    target = new_directory(output) if output else None
    rows, skipped = [], []
    previous_error = old_mask = None
    worst = None
    moving = False
    previous = raster(bundle, start, resource, at=at, roi=roi)
    prior = luma(previous.values())
    for frame in range(start + 1, end + 1):
        now, before = bundle.frame(frame), bundle.frame(frame - 1)
        current = raster(bundle, frame, resource, at=at, roi=roi)
        require(current.region == previous.region, "Select a common ROI across frames", "IncompleteCoverage")
        values = luma(current.values())
        reset = now["cutSerial"] != before["cutSerial"] or (
            now.get("evidence", {}).get("generation") != before.get("evidence", {}).get("generation"))
        if reset:
            skipped.append({"frame": frame, "reason": "Camera cut or graph generation change"})
            previous_error = old_mask = None
            previous, prior = current, values
            continue
        moving |= now["camera"] != before["camera"]
        flow = raster(bundle, frame, motion, roi=current.region) if motion else None
        def jitter(row):
            return next((o["values"]["jitter"] for o in row.get("observations", [])
                         if o["checkpoint"] == "PathSampling" and o["pass"] + ".motionVectors" == motion), None)
        j0, j1 = jitter(before), jitter(now)
        delta = np.subtract(j1, j0) if j0 is not None and j1 is not None else (0, 0)
        warp, inside = mapping(current, previous, flow, units, delta)
        aligned = warp(prior)
        valid = inside & np.isfinite(values) & np.isfinite(aligned)
        nonfinite = int(np.count_nonzero(~np.isfinite(values) | ~np.isfinite(prior)))
        if flow:
            nonfinite += int(np.count_nonzero(~np.isfinite(flow.values()[..., :2]).all(axis=2)))
        if depth:
            dep = [raster(bundle, f, depth, roi=current.region) for f in (frame - 1, frame)]
            require(all(im.extent == current.extent and im.raw.shape[2] == 1 for im in dep), "Depth coverage mismatch")
            d0, d1 = (linear_distance(im, row["camera"], depth_mode) for im, row in zip(dep, (before, now)))
            nonfinite += int(np.count_nonzero(~np.isfinite(d0) | ~np.isfinite(d1)))
            d0 = warp(d0)
            valid &= np.isfinite(d0) & np.isfinite(d1) & (np.abs(d0 - d1) <= depth_tolerance * np.maximum(np.abs(d1), 1e-9))
        n = int(valid.sum())
        coverage = n / valid.size
        row = {"frame": frame, "coverage": coverage, "valid": n, "outside": int((~inside).sum()),
               "jitterDelta": list(map(float, delta)) if j0 is not None and j1 is not None else None,
               "maskedInside": int(inside.sum() - n),
               "nonFinite": nonfinite, "failures": ["nonFinite"] if nonfinite else [], "changes": now["changes"]}
        error = values - aligned
        residual = np.abs(error)
        if n:
            comparable = residual[valid]
            y, x = np.unravel_index(np.argmax(np.where(valid, residual, -1)), valid.shape)
            row.update(mae=float(comparable.mean()), p95=float(np.percentile(comparable, 95)),
                       maxAbs=float(comparable.max()), worstPixel=[int(x) + current.origin[0], int(y) + current.origin[1]])
            if coverage >= min_coverage and max_residual is not None and row["p95"] > max_residual:
                row["failures"].append("p95")
            if previous_error is not None:
                # Second difference along the same motion trajectory. Do not
                # sample across a cut, a rejected depth or invalid neighbours.
                mask = valid & (warp(old_mask.astype(float)) >= 1 - 1e-6)
                if mask.any():
                    flicker = np.abs(error - warp(previous_error))[mask]
                    row["flickerP95"] = float(np.percentile(flicker, 95))
                    row["flickerCoverage"] = float(mask.mean())
                    if (max_flicker is not None and mask.mean() >= min_coverage and
                            row["flickerP95"] > max_flicker):
                        row["failures"].append("flickerP95")
            if reference:
                for j in (frame - 1, frame):
                    frame_match(bundle, reference, j)
                source = [raster(reference, j, resource, at=at, roi=current.region) for j in (frame - 1, frame)]
                require(all(im.extent == current.extent for im in source), "Reference extent mismatch")
                ref0, ref1 = (luma(im.values()) for im in source)
                back = warp(ref0) - ref1
                changed = valid & np.isfinite(back) & (np.abs(back) > 1e-3)
                row["referenceChanged"] = int(changed.sum())
                if changed.any():
                    fraction = (values[changed] - ref1[changed]) / back[changed]
                    row["previousColorFractionMedian"] = float(np.median(fraction))
            score = (bool(row["failures"]), row["p95"], row["maxAbs"])
            if target and (worst is None or score > worst[0]):
                worst = (score, frame, display(previous), display(current), heatmap(np.where(valid, residual, np.nan), scale))
        rows.append(row)
        previous_error, old_mask = np.where(valid, error, 0), valid
        previous, prior = current, values
    available(rows, "All transitions cross a camera cut or a graph reset", "NoContinuousFrames")
    failures = [r["frame"] for r in rows if r["failures"]]
    missing = [r["frame"] for r in rows if r["valid"] == 0 or r["coverage"] < min_coverage]
    reasons = []
    if missing:
        reasons.append("Insufficient valid reprojection coverage")
    if max_flicker is not None and not any(r.get("flickerCoverage", 0) >= min_coverage and "flickerP95" in r for r in rows):
        reasons.append("Flicker needs three continuous frames with valid coverage")
    if moving and not motion:
        reasons.append("Camera moves without motion vectors. Only unaligned screen-space changes measured.")
    status = "passed" if max_residual is not None or max_flicker is not None else "ok"
    if reasons:
        status = "inconclusive"
    if failures and (not moving or motion or any(r["nonFinite"] for r in rows)):
        status = "failed"
    report = {"status": status, "resource": resource, "motion": motion, "depth": depth, "depthMode": depth_mode,
              "convention": f"current to previous {units}" if motion else "screen space",
              "evaluated": len(rows), "failed": len(failures), "firstFailure": failures[0] if failures else None,
              "lowCoverage": missing[:top], "excluded": skipped[:top], "excludedCount": len(skipped),
              "worst": sorted(rows, key=lambda r: (bool(r["failures"]), r.get("p95", -1), r.get("maxAbs", -1)),
                              reverse=True)[:top], "reasons": reasons,
              "scope": "Luma residuals and second differences. Lighting changes and disocclusion can contribute."}
    if target:
        report["directory"] = str(target)
        if worst:
            report["illustratedFrame"] = worst[1]
            for label, image in zip(("previous", "current", "residual"), worst[2:]):
                write_new(target / f"{label}.png", png(image))
        write_json(target / "temporal.json", {**report, "frames": rows, "excluded": skipped})
    return report
