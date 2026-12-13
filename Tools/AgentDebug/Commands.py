"""The CLI and MCP stdio interface use exactly the same tool definitions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import Compare, Images, Inspect, Performance, Queries, Runner, Temporal
from .Bundle import Bundle
from .Common import decode, require


@dataclass(frozen=True)
class Command:
    description: str
    handler: object
    required: tuple[str, ...]
    options: tuple[str, ...] = ()
    positional: tuple[str, ...] = ()

    def schema(self, omit=()):
        return {"type": "object", "additionalProperties": False,
                "properties": {k: PARAMETERS[k] for k in self.required + self.options if k not in omit},
                "required": [k for k in self.required if k not in omit]}


def arg(kind, description, **extra):
    return {"type": kind, "description": description, **extra}


def array(kind, description, count=None):
    return arg("array", description, items={"type": kind}, minItems=count or 1, maxItems=count or 4096)


PARAMETERS = {
    "bundle": arg("string", "Debug bundle directory."),
    "movie": arg("string", "Explicit MP4 or GIF path to verify against the recording digest."),
    "baseline": arg("string", "Reference bundle directory."),
    "candidate": arg("string", "Candidate bundle directory, or LookDev executable for experiment."),
    "reference": arg("string", "Aligned temporal reference bundle."),
    "case": arg("string", "Version 1 LookDev case JSON file."),
    "output": arg("string", "New output file or directory. Existing files are never replaced."),
    "record": arg("string", "Optional new MP4 or GIF movie."),
    "ffmpeg": arg("string", "Trusted FFmpeg executable."),
    "executable": arg("string", "Trusted LookDev executable."),
    "timeout": arg("integer", "Per-process timeout in seconds.", minimum=1, maximum=86400),
    "frame": arg("integer", "Zero-based output frame, excluding warmup.", minimum=0),
    "frames": array("integer", "Explicit output frame indices. Omit for all."),
    "start": arg("integer", "First output frame (inclusive).", minimum=0),
    "end": arg("integer", "Last output frame (inclusive).", minimum=0),
    "until_frame": arg("integer", "Replay from initialization through this output frame, inclusive.", minimum=0),
    "inspect_plan": arg("object", "Replay evidence selection. Accepts the result of plan."),
    "resource": arg("string", "Resource ID or 'final' for a retained lossless frame."),
    "resources": array("string", "Texture IDs to inspect on replay."),
    "at": arg("string", "Select an exact PASS/CHECKPOINT."),
    "pass_name": arg("string", "Exact pass name."),
    "checkpoint": arg("string", "Exact checkpoint name."),
    "prefix": arg("string", "Filter by name prefix."),
    "limit": arg("integer", "Page size.", minimum=1, maximum=256),
    "offset": arg("integer", "Zero-based page start, or absolute buffer element.", minimum=0),
    "top": arg("integer", "Maximum number of ranked rows.", minimum=1, maximum=256),
    "x": arg("integer", "Original texture x, zero-based.", minimum=0),
    "y": arg("integer", "Original texture y, zero-based from top.", minimum=0),
    "sample": arg("integer", "Path sample index.", minimum=0, maximum=15),
    "layer": arg("integer", "Absolute volume slice.", minimum=0),
    "roi": array("integer", "Original x,y,width,height in texels.", 4),
    "view": arg("string", "PNG visualization.", enum=list(Images.VIEWS)),
    "bounds": array("number", "Display minimum,maximum.", 2),
    "motion_scale": arg("number", "Full-scale motion magnitude in pixels.", exclusiveMinimum=0),
    "exposure": arg("number", "Exposure stops for RGB or linear preview.", minimum=-48, maximum=48),
    "channels": arg("string", "Channels. Auto excludes alpha.", enum=["auto", "all", "r", "g", "b", "a"]),
    "scale": arg("number", "Heatmap scale in source units.", exclusiveMinimum=0),
    "peak": arg("number", "Fixed signal range for PSNR/SSIM, default 1.", exclusiveMinimum=0),
    "limits": arg("object", "Gate thresholds. psnr and ssim are floors, others are ceilings.",
                  properties={name: {"type": "number"} for name in Compare.METRICS}, additionalProperties=False),
    "tolerance": arg("number", "Maximum absolute channel error before counting a bad pixel.", minimum=0),
    "allow_different": arg("boolean", "Permit intentionally different views or source settings."),
    "motion": arg("string", "Current-to-previous motion texture ID."),
    "units": arg("string", "Motion units.", enum=["uv", "pixels"]),
    "depth": arg("string", "Depth texture ID for occlusion rejection."),
    "depth_mode": arg("string", "Depth convention.", enum=["auto", "standard", "reverse", "linear"]),
    "depth_tolerance": arg("number", "Relative linear-depth tolerance.", minimum=0),
    "min_coverage": arg("number", "Minimum fraction of valid pixels.", minimum=0, maximum=1),
    "max_residual": arg("number", "P95 absolute aligned luma residual limit.", minimum=0),
    "max_flicker": arg("number", "P95 temporal second-difference limit.", minimum=0),
    "section": arg("boolean", "Rank nested profiling scopes."),
    "variant": arg("object", "Candidate setting overrides. Use {} for an A/A run."),
    "blocks": arg("integer", "Number of independent ABBA blocks.", minimum=2, maximum=16),
    "metric": arg("string", "Primary timing.", enum=["graphGpuMs", "graphCpuMs", "renderWallMs", "passGpuMs", "passCpuMs"]),
    "minimum_gain": arg("number", "Minimum fractional gain."),
    "maximum_graph_regression": arg("number", "Allowed fractional graph regression."),
    "noise_floor": arg("number", "Minimum credible fractional separation."),
    "count": arg("integer", "Maximum preview frames.", minimum=1, maximum=240),
    "width": arg("integer", "Preview width in pixels.", minimum=64, maximum=1600),
    "method": arg("string", "Allowlisted live method.", enum=list(Queries.LIVE_READ + Queries.LIVE_WRITE)),
    "params": arg("object", "Live method parameters."),
    "ctl": arg("string", "Trusted metallicctl executable."),
    "pid": arg("integer", "Pinned engine process ID.", minimum=1),
    "session": arg("string", "Pinned session returned by hello."),
}


def run_replay(bundle, **opts):
    return Runner.run(replay=bundle.path, **opts)


def stats(bundle, frame, **opts):
    return Images.statistics(Images.raster(bundle, frame, **opts))


def resources(bundle, frame, **opts):
    return bundle.resources(frame, **opts)


def capabilities():
    return {"version": 1, "bundle": "metallic.debug-bundle.v1", "tools": {
        k: {"description": c.description, "required": c.required, "optional": c.options} for k, c in COMMANDS.items()},
        "parameters": PARAMETERS, "textureLayouts": sorted(Images.FORMATS),
        "statuses": {"ok": 0, "passed": 0, "failed": 1, "error": 2, "inconclusive": 3}}


def case_schema():
    directory = Path(__file__).parent
    return {"schema": decode((directory / "Case.schema.json").read_bytes()),
            "examples": {path.stem: decode(path.read_bytes()) for path in sorted((directory / "Examples").glob("*.json"))}}


def report(**kwargs):
    from .Report import report as generate
    return generate(**kwargs)


def sheet(**kwargs):
    from .Report import contact_sheet
    return contact_sheet(**kwargs)


PAGE = ("offset", "limit")
SELECT = ("resource", "at", "layer", "roi")
DISPLAY = ("view", "bounds", "motion_scale", "exposure", "depth_mode")
PAIR = ("baseline", "candidate")
FRAME = ("bundle", "frame")
PIXEL = FRAME + ("x", "y")
RUN = ("record", "ffmpeg", "timeout", "until_frame")
BUNDLE = ("bundle",)
COMMANDS = {
    "capabilities": Command("Discover commands, arguments, formats and exit codes.", capabilities, ()),
    "case-schema": Command("Read the v1 LookDev JSON Schema and bundled examples.", case_schema, ()),
    "summary": Command("Read bundle identity, retention, trigger and timing coverage.", lambda bundle: bundle.summary(), BUNDLE),
    "verify": Command("Check digests and execution stamps.", lambda bundle, **opts: bundle.verify(**opts), BUNDLE, ("movie",)),
    "frames": Command("Page through output frames with their timing, events and evidence IDs.", Queries.frames, BUNDLE, PAGE),
    "frame": Command("Inspect one frame, camera, pass timings, artifacts and submitted parameters.", Queries.frame, FRAME),
    "settings": Command("Discover initial typed runtime settings and bounds.", Queries.settings, BUNDLE, ("prefix",) + PAGE),
    "graph": Command("Inspect graph edges and execution order.", Queries.graph, FRAME, ("pass_name",)),
    "resources": Command("List observed resource bindings and actual capture/probe eligibility.", resources, FRAME,
                         ("pass_name", "checkpoint", "prefix") + PAGE),
    "validation": Command("Check recorded validation errors, dropped messages and coverage.", Queries.validation, BUNDLE, PAGE),
    "plan": Command("Plan exact texture ROI captures for replay using observed resources.", Queries.plan,
                    FRAME + ("resources",), ("roi", "at")),
    "pixel": Command("Inspect ordered checkpoint values and resolve VBuffer ownership when captured.", Inspect.pixel,
                     PIXEL, ("resource", "at", "layer")),
    "trace": Command("Decode an instrumented OpenPBR GPU path sample with hit, RNG, lighting and scatter data.",
                     Inspect.trace, PIXEL, ("sample",)),
    "buffer": Command("Read typed buffer elements with verified storage coverage.", Inspect.buffer,
                      FRAME + ("resource",), PAGE + ("at",)),
    "stats": Command("Summarize a numeric texture including non-finite channels.", stats, FRAME, SELECT),
    "export": Command("Write a texture or ROI to a new PNG preview, EXR or NPY.", Images.export,
                      FRAME + ("output",), SELECT + DISPLAY),
    "compare": Command("Gate lossless A/B images, optional heatmap and JSON directory.", Compare.compare,
                       PAIR, SELECT + ("frames", "channels", "limits", "tolerance", "peak", "allow_different", "output", "scale", "top"), PAIR),
    "localize": Command("Find the earliest observed texture divergence in matching captured passes, with coverage gaps.",
                        Compare.localize, PAIR, ("frame", "top", "allow_different"), PAIR),
    "temporal": Command("Measure temporal residuals, optional motion alignment and depth rejection.", Temporal.temporal,
                        BUNDLE, ("resource", "start", "end", "roi", "motion", "units", "depth", "depth_mode",
                                 "depth_tolerance", "reference", "max_residual", "max_flicker", "min_coverage",
                                 "output", "top", "scale", "at")),
    "perf": Command("Rank benchmark graph, pass or section timing distributions.", Performance.summarize,
                    BUNDLE, ("top", "pass_name", "section")),
    "perf-compare": Command("Compare two matched benchmark distributions without a significance claim.",
                            Performance.compare_timings, PAIR, ("top",), PAIR),
    "report": Command("Generate a self-contained HTML viewer and JSON summary in a new directory.", report,
                      BUNDLE + ("output",), ("baseline", "count", "width", "limits", "tolerance", "scale")),
    "sheet": Command("Write an annotated PNG contact sheet.", sheet, BUNDLE + ("output",), ("count", "width")),
    "run": Command("Execute a trusted case in LookDev. Optionally record MP4/GIF.", Runner.run,
                   ("case", "output", "executable"), RUN, ("case",)),
    "replay": Command("Replay from startup, optionally retaining a requested frame or adding capture requests.",
                      run_replay, BUNDLE + ("output", "executable"), RUN + ("inspect_plan",)),
    "experiment": Command("Gate image fidelity then run independent A/B/B/A processes and estimate timing confidence.",
                          Runner.experiment, ("case", "output", "executable", "variant"),
                          ("candidate", "blocks", "metric", "pass_name", "minimum_gain", "maximum_graph_regression",
                           "noise_floor", "tolerance", "limits", "timeout"), ("case",)),
    "live": Command("Query or control an explicitly pinned local debug session.", Queries.live,
                    ("ctl", "pid", "session", "method"), ("params",)),
}


def execute(name, args):
    args = dict(args)
    require(name in COMMANDS, "Unknown command")
    command = COMMANDS[name]
    require(set(command.required) <= args.keys() <= set(command.required + command.options), "Unexpected or missing arguments")
    for key in ("bundle", "baseline", "candidate", "reference"):
        if key in args and not (key == "candidate" and name == "experiment"):
            args[key] = Bundle(args[key])
    if name in ("compare", "perf-compare", "localize"):
        args["a"], args["b"] = args.pop("baseline"), args.pop("candidate")
    if name == "replay" and isinstance(args.get("inspect_plan"), dict) and args["inspect_plan"].get("status") == "ok":
        args["inspect_plan"] = {k: v for k, v in args["inspect_plan"].items() if k != "status"}
    result = command.handler(**args)
    return {"status": "ok", **result}
