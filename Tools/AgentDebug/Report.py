"""Build a portable, self-contained reviewer from verified evidence."""
from __future__ import annotations

import base64
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .Common import MIB, available, encode, integer, new_directory, require, write_json, write_new
from .Compare import compare, heatmap, localize, metrics
from .Images import display, from_artifact, raster
from .Inspect import visible_delta
from .Performance import summarize
from .Queries import compact, validation

MAX_EMBED = 48 * MIB


def indices(bundle, count, special=()):
    integer(count, "count", 1, 240)
    if count >= bundle.count:
        return list(range(bundle.count))
    trigger = bundle.manifest.get("trigger") or {}
    choices = dict.fromkeys(i for i in (*special, trigger.get("frame"), 0, bundle.count - 1) if i is not None)
    for row in bundle.rows:
        if row.get("captures") or row["changes"]:
            choices.setdefault(row["frame"], None)
        if len(choices) >= count:
            break
    n = max(0, count - len(choices))
    if n:
        others = [i for i in range(bundle.count) if i not in choices]
        for i in range(n):
            choices[others[(2 * i + 1) * len(others) // (2 * n)]] = None
    return sorted(list(choices)[:count])


def thumb(rgb, width):
    image = Image.fromarray(rgb)
    image.thumbnail((width, max(width, 720)), Image.Resampling.LANCZOS)
    return image


def inline(rgb, width):
    image = thumb(rgb, width)
    data = BytesIO()
    image.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def contact_sheet(bundle, output, count=12, width=320):
    available(not bundle.benchmark, "No images in benchmark mode")
    require(Path(output).suffix.lower() == ".png", "Contact sheet needs a .png output")
    integer(count, "count", 1, 64)
    integer(width, "width", 64, 960)
    selected = indices(bundle, count)
    columns = min(4, len(selected))
    height = min(max(width, 720), round(width * bundle.height / bundle.width))
    dx, dy = width + 12, height + 40
    size = columns * dx + 12, math.ceil(len(selected) / columns) * dy + 68
    require(size[0] * size[1] <= 40_000_000, "Sheet too large. Reduce count or width.", "BudgetExceeded")
    image = Image.new("RGB", size, "#111821")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    draw.text((15, 16), "METALLIC   /   " + bundle.case["sample"], fill="#d8e4ea", font=font)
    for pos, i in enumerate(selected):
        x, y = 12 + pos % columns * dx, 54 + pos // columns * dy
        picture = thumb(bundle.pixels(i, thumbnail=i not in bundle.saved), width)
        image.paste(picture, (x + (width-picture.width)//2, y + (height-picture.height)//2))
        label = f"F{i:04}    {bundle.frame(i)['time']:.3f}s"
        draw.text((x, y + height + 7), label, fill="#64dfbc" if i in bundle.saved else "#93a8c2", font=font)
    data = BytesIO()
    image.save(data, format="PNG")
    return {"output": write_new(output, data.getvalue()), "frames": selected,
            "fromThumbnails": [i for i in selected if i not in bundle.saved]}


def layer(image):
    name = image.name.rsplit(".", 1)[-1]
    if name in ("depth", "deviceDepth", "guideDepth", "linearDepth", "guideLinearDepth"):
        return "depth"
    if name == "motionVectors":
        return "motion"
    if name == "visibility":
        return "visibility"
    return "auto"


def layer_preview(asset, references, camera, width, tolerance, scale):
    image = from_artifact(asset)
    view = layer(image)
    matches = [source for source in references if source.selection == asset.selection]
    left = from_artifact(matches[0]) if len(matches) == 1 else None
    bounds = None
    if left is not None and view == "auto" and image.raw.dtype.kind == "f" and image.raw.shape[2] < 3:
        # A shared scalar range prevents normalization from hiding a difference.
        lows, highs = [], []
        for picture in (left, image):
            data = picture.values()[..., 0]
            values = data[np.isfinite(data)]
            if values.size:
                lows.append(float(values.min()))
                highs.append(float(values.max()))
        if lows and min(lows) < max(highs):
            bounds = (min(lows), max(highs))
    info = {"current": inline(display(image, view, bounds=bounds, camera=camera), width),
            "region": image.region, "view": view, "resource": asset.name}
    if left is not None:
        stats, diff = metrics(left, image, tolerance)
        info.update(comparison=stats, difference=inline(heatmap(diff, scale), width),
                    reference=inline(display(left, view, bounds=bounds, camera=camera), width))
    return info


def report(bundle, output, baseline=None, count=24, width=640, limits=None, tolerance=0.0, scale=0.1):
    integer(width, "width", 64, 1600)
    verified = bundle.verify()
    summary = bundle.summary()
    performance = summarize(bundle)
    gate = None
    location = None
    if baseline is not None:
        baseline.verify()
        gate = compare(baseline, bundle, tolerance=tolerance, limits=limits, scale=scale)
        location = localize(baseline, bundle)
    else:
        require(not limits and tolerance == 0, "A comparison gate requires a baseline")
    checks = validation(bundle, limit=8) if bundle.manifest["validation"] else None
    status = (gate or {}).get("status", "ok")
    if checks and status != "failed" and checks["status"] != "passed":
        status = checks["status"]
    if bundle.benchmark and not performance["eligible"]:
        status = "inconclusive"
    featured = [gate["firstFailure"], location["frame"], gate["worst"][0]["frame"]] if gate else []
    selected = indices(bundle, count, featured)
    start = (gate or {}).get("firstFailure")
    if start is None and location and location["different"]:
        start = location["frame"]
    if start is None:
        start = (summary["trigger"] or {}).get("frame")
    if start not in selected:
        start = selected[0]
    rows = []
    size = 0
    for index in selected:
        row = bundle.frame(index)
        info = compact(bundle, row)
        info.update(camera=row["camera"], passes=[{k: v for k, v in node.items() if k != "sections"}
                                                for node in row["timing"]["nodes"]],
                    observations=row.get("observations", []), artifacts=[], layers={}, preview={})
        if not bundle.benchmark:
            rgb = bundle.pixels(index, thumbnail=index not in bundle.saved)
            info["preview"]["current"] = inline(rgb, width)
            if baseline is not None:
                left, right = raster(baseline, index), raster(bundle, index)
                stats, diff = metrics(left, right, tolerance)
                info["comparison"] = stats
                info["preview"]["reference"] = inline(left.raw, width)
                info["preview"]["difference"] = inline(heatmap(diff, scale), width)
            references = baseline.artifacts(index) if baseline is not None else []
            for asset in bundle.artifacts(index):
                item = asset.description()
                if item["kind"] == "buffer" and baseline is not None:
                    peers = [p for p in references if p.selection == asset.selection]
                    if len(peers) == 1 and peers[0].metadata["sha256"] != asset.metadata["sha256"]:
                        item["differentBytes"] = True
                        item.update(visible_delta(baseline, bundle, index, peers[0], asset))
                info["artifacts"].append(item)
                if item["kind"] != "texture" or item["resource"].endswith(".pathDiagnostics"):
                    continue
                if len(info["layers"]) >= 10 or item["roi"]["width"] * item["roi"]["height"] > 9_000_000:
                    continue
                label = f"{asset.name} @ {item['pass']}/{item['checkpoint']}"
                if label in info["layers"]:
                    label += f" · {len(info['layers']) + 1}"
                info["layers"][label] = layer_preview(asset, references, row["camera"], width, tolerance, scale)
        size += len(encode(info).encode())
        require(size < MAX_EMBED, "HTML preview exceeds 48 MiB. Reduce --count or --width.", "BudgetExceeded")
        rows.append(info)
    document = {"schema": "metallic.report.v1", "status": status, "summary": summary, "integrity": verified,
                "benchmark": performance, "validation": checks, "comparison": gate, "selected": selected, "start": start,
                "baseline": str(baseline.path) if baseline else None, "scale": scale, "localization": location,
                "inputs": bundle.manifest.get("inputs"), "caseSha256": bundle.manifest["caseSha256"],
                "executableSha256": bundle.manifest.get("executableSha256"),
                "recordingSha256": bundle.manifest.get("recordingSha256")}
    template = Path(__file__).with_name("Report.html").read_text(encoding="utf-8")
    payload = encode({**document, "frames": rows}).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    directory = new_directory(output)
    machine = write_json(directory / "report.json", {**document, "frames": [
        {k: v for k, v in r.items() if k not in ("preview", "layers")} for r in rows]})
    html = write_new(directory / "index.html", template.replace("/*METALLIC_REPORT*/", payload))
    return {"status": status, "html": html, "json": machine, "previewCount": len(rows),
            "firstFailure": gate["firstFailure"] if gate else None, "verified": verified["checked"]}
