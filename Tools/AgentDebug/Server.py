"""Local MCP stdio adapter. All paths and optional live bindings are pinned at startup."""
from __future__ import annotations

import base64
import sys
from pathlib import Path

from PIL import Image
from jsonschema import Draft202012Validator

from . import Images, Queries
from .Bundle import Bundle
from .Commands import BUNDLE, COMMANDS, DISPLAY, PARAMETERS, SELECT, Command, execute
from .Common import MIB, Problem, bounded, child, decode, encode, require, response_error

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE = MIB
MAX_RESULT = 192 * 1024


def preview(bundle, frame, **kwargs):
    source = Bundle(bundle)
    selection = {k: kwargs.pop(k) for k in SELECT if k in kwargs}
    image = Images.raster(source, frame, **selection)
    require(image.region[2] * image.region[3] <= 9_000_000, "Use an ROI for images over 9 MP", "BudgetExceeded")
    thumbnail = Image.fromarray(Images.display(image, camera=source.frame(frame)["camera"], **kwargs))
    thumbnail.thumbnail((640, 480), Image.Resampling.LANCZOS)
    from io import BytesIO
    buf = BytesIO()
    thumbnail.save(buf, format="PNG")
    return {"status": "ok", "frame": frame, "previewSize": thumbnail.size, **image.describe()}, {
        "type": "image", "mimeType": "image/png", "data": base64.b64encode(buf.getvalue()).decode("ascii")}


def ok(identifier, result):
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def error(identifier, code, message):
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


def tool_result(identifier, response, version, image=None):
    data = encode(response)
    if len(data.encode()) > MAX_RESULT:
        response = response_error(Problem("BudgetExceeded", "Response exceeds 192 KiB. Use an ROI or a smaller page."))
        data = encode(response)
        image = None
    result = {"content": [{"type": "text", "text": data}], "isError": response.get("status") == "error"}
    if image:
        result["content"].append(image)
    if version in VERSIONS[:2]:
        result["structuredContent"] = response
    return ok(identifier, result)


class LocalTools:
    def __init__(self, root, outputs=None, executable=None, ffmpeg=None, ctl=None,
                 pid=None, session=None, allow_control=False):
        self.root = Path(root).resolve(strict=True)
        require(self.root.is_dir(), "Expected an existing evidence root")
        self.outputs = Path(outputs).resolve(strict=True) if outputs else None
        require(not outputs or self.outputs.is_dir(), "Expected an existing output directory")
        require(not executable or outputs, "Running a case requires --outputs")
        require(not ffmpeg or executable, "Recording requires a configured LookDev executable")
        require(all(v is not None for v in (ctl, pid, session)) or all(v is None for v in (ctl, pid, session)),
                "Live tools require --ctl, --pid, and --session together")
        require(not allow_control or ctl, "Live changes require an explicitly pinned engine")
        self.binary = self._trusted(executable)
        self.encoder = self._trusted(ffmpeg)
        self.ctl = self._trusted(ctl)
        self.pid, self.session = pid, session
        self.allow_control = allow_control
        self.registry = {}
        self.validators = {}
        self.version = None
        self.ready = False
        for name, command in COMMANDS.items():
            if name in ("experiment", "capabilities") or (name == "live" and not self.ctl):
                continue
            if name in ("run", "replay") and not self.binary:
                continue
            if not self.outputs and "output" in command.required:
                continue
            self._register(name, command)
        self._register("preview", Command("View a bounded PNG of a recorded frame or texture inline.",
                                          preview, BUNDLE + ("frame",), SELECT + DISPLAY))

    @staticmethod
    def _trusted(path):
        if not path:
            return None
        path = Path(path).resolve(strict=True)
        require(path.is_file(), "Expected a trusted executable")
        if sys.platform == "win32":
            require(path.suffix.lower() == ".exe", "Use a native executable")
        return path

    def _register(self, name, command):
        omit = {"ctl", "pid", "session", "executable", "ffmpeg"}
        if not self.outputs:
            omit.add("output")
        if not self.encoder:
            omit.add("record")
        schema = command.schema(omit)
        if name == "live" and not self.allow_control:
            schema["properties"]["method"] = {**PARAMETERS["method"], "enum": list(Queries.LIVE_READ)}
        public = "metallic_" + name.replace("-", "_")
        writes = "output" in schema["properties"] or name == "live" and self.allow_control
        self.registry[public] = (name, {"name": public, "description": command.description,
            "inputSchema": schema, "annotations": {"readOnlyHint": not writes,
            "destructiveHint": bool(name == "live" and self.allow_control), "openWorldHint": False}})
        self.validators[public] = Draft202012Validator(schema)

    def invoke(self, public, arguments):
        name = self.registry[public][0]
        args = dict(arguments)
        for key in ("bundle", "case", "baseline", "candidate", "reference", "movie"):
            if key in args:
                args[key] = child(self.root, args[key])
        for key in ("output", "record"):
            if key in args:
                args[key] = child(self.outputs, args[key])
                require(not args[key].exists(), "Use a new output path", "AlreadyExists")
        if name == "preview":
            return preview(**args)
        if name in ("run", "replay"):
            # Case files are trusted project inputs. Restrict this transport to
            # built-in samples and never forward a caller-supplied command.
            spec = (decode(bounded(args["case"], 4 * MIB)) if name == "run" else Bundle(args["bundle"]).case)
            require("scene" not in spec and "hdri" not in spec, "Use CLI for explicit scene or HDRI paths", "Unsupported")
            require(spec.get("frames", 0) <= 3600 and spec.get("warmup", 0) <= 3600 and
                    spec.get("budgetMiB", 512) <= 1024 and args.get("inspect_plan", {}).get("budgetMiB", 512) <= 1024
                    and args.get("timeout", 300) <= 900, "Case exceeds the local service budget", "BudgetExceeded")
            args["executable"] = self.binary
            if "record" in args:
                args["ffmpeg"] = self.encoder
        if name == "live":
            require(self.allow_control or args["method"] in Queries.LIVE_READ, "Live changes are disabled")
            args.update(ctl=self.ctl, pid=self.pid, session=self.session)
        return execute(name, args), None

    def dispatch(self, message):
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return error(None, -32600, "Invalid request")
        method = message["method"]
        if "id" not in message:
            if method == "notifications/initialized" and self.version:
                self.ready = True
            return None
        identifier = message["id"]
        if type(identifier) not in (int, str):
            return error(None, -32600, "Expected an integer or string request ID")
        params = message.get("params", {})
        if not isinstance(params, dict):
            return error(identifier, -32602, "Expected params object")
        if method == "ping":
            return ok(identifier, {})
        if method == "initialize":
            if self.version or not isinstance(params.get("protocolVersion"), str):
                return error(identifier, -32602, "Expected one initialization with a protocolVersion")
            version = params["protocolVersion"]
            self.version = version if version in VERSIONS else VERSIONS[0]
            return ok(identifier, {"protocolVersion": self.version, "serverInfo": {"name": "metallic", "version": "1.0"},
                "capabilities": {"tools": {"listChanged": False}},
                "instructions": "Paths are relative to the configured roots with forward slashes. "
                                "Start with metallic_summary. Use metallic_preview for pixels and metallic_verify for integrity."})
        if not self.ready:
            return error(identifier, -32002, "Initialize the server first")
        if method == "tools/list":
            if params.get("cursor"):
                return error(identifier, -32602, "Invalid cursor")
            return ok(identifier, {"tools": [entry for _, entry in self.registry.values()]})
        if method != "tools/call":
            return error(identifier, -32601, "Method not found")
        public, args = params.get("name"), params.get("arguments", {})
        if not isinstance(public, str) or public not in self.registry:
            return error(identifier, -32602, "Unknown or disabled tool")
        invalid = next(self.validators[public].iter_errors(args), None)
        if invalid:
            return error(identifier, -32602, invalid.message[:512])
        try:
            result, image = self.invoke(public, args)
            return tool_result(identifier, result, self.version, image)
        except Exception as exc:
            return tool_result(identifier, response_error(exc), self.version)


def serve(**kwargs):
    server = LocalTools(**kwargs)
    source = sys.stdin.buffer
    while line := source.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE:
            while line and not line.endswith(b"\n"):
                line = source.readline(MAX_LINE + 1)
            response = error(None, -32600, "Request over 1 MiB")
        else:
            try:
                response = server.dispatch(decode(line))
            except (ValueError, Problem, RecursionError, UnicodeError):
                response = error(None, -32700, "Invalid JSON")
        if response is not None:
            sys.stdout.buffer.write(encode(response).encode() + b"\n")
            sys.stdout.buffer.flush()
    return 0
