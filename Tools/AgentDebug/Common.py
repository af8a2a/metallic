"""Shared IO and result contracts for the CLI and the stdio server."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

MIB = 1 << 20


class Problem(Exception):
    def __init__(self, code, message, status="error"):
        self.code = code
        self.status = status
        super().__init__(message)


def require(condition, message, code="InvalidArgument"):
    if not condition:
        raise Problem(code, message)


def available(condition, message, code="NotCaptured"):
    if not condition:
        raise Problem(code, message, "inconclusive")


def integer(value, name, low=0, high=2**63 - 1):
    require(type(value) is int and low <= value <= high, f"Invalid {name}, expected integer {low}..{high}")
    return value


def finite(value, name):
    require(type(value) in (int, float) and math.isfinite(value), f"{name} must be finite")
    return value


def lossless(obj):
    if set(obj) == {"$type", "value"}:
        kind = obj["$type"]
        if kind in ("u64", "i64"):
            v = obj["value"]
            require(isinstance(v, str) and re.fullmatch(r"-?[0-9]{1,20}", v), "Malformed integer tag")
            return integer(int(v), kind, 0 if kind == "u64" else -(2**63), 2**64 - 1 if kind == "u64" else 2**63 - 1)
    return obj


def decode(data, wire=False):
    def convert(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON key")
        return lossless(obj) if wire else obj

    def numeric(token):
        return finite(float(token), "JSON number")

    return json.loads(data, object_pairs_hook=convert, parse_float=numeric, parse_constant=numeric)


def encode(value, pretty=False):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None,
                      separators=None if pretty else (",", ":"))


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bounded(path, limit):
    path = Path(path)
    require(path.is_file(), f"Missing file {path}", "InvalidFile")
    require(path.stat().st_size <= limit, f"{path.name} exceeds {limit} bytes", "BudgetExceeded")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, f"{path.name} grew beyond the size limit", "BudgetExceeded")
    return data


def child(root, name):
    require(isinstance(name, str) and name and not any(c in name for c in (":", "\\", "\0")) and
            all(part not in ("", ".", "..") and part[-1] not in " ." for part in name.split("/")),
            "Expected a relative path inside the evidence directory", "InvalidPath")
    root = Path(root).resolve(strict=True)
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path != root, "Path escapes evidence directory", "InvalidPath")
    return path


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    with path.open("xb") as stream:
        stream.write(data)
    return str(path.resolve())


def write_json(path, obj):
    return write_new(path, encode(obj, pretty=True) + "\n")


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def response_error(exc):
    if isinstance(exc, Problem):
        return {"status": exc.status, "error": {"code": exc.code, "message": str(exc)}}
    return {"status": "error", "error": {"code": type(exc).__name__, "message": str(exc)[:2048]}}
