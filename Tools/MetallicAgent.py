#!/usr/bin/env python3
"""Metallic offline and live diagnostics. stdout is always JSON except --help."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from AgentDebug.Common import MIB, Problem, bounded, decode, encode, response_error


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Problem("InvalidArgument", message)


def json_argument(text):
    return decode(bounded(Path(text[1:]), 4 * MIB) if text.startswith("@") else text)


def cli_type(spec):
    def array(text):
        convert = {"number": float, "integer": int, "string": str}[spec["items"]["type"]]
        return [convert(value) for value in text.split(",")]

    return {"number": float, "integer": int, "string": str, "object": json_argument, "array": array}[spec["type"]]


def parser():
    from AgentDebug.Commands import COMMANDS

    root = Parser(description="Inspect a Metallic debug bundle, run a case, or serve local tools.")
    root.add_argument("--pretty", action="store_true", help="Indent the JSON response.")
    commands = root.add_subparsers(dest="command", required=True)
    for name, tool in COMMANDS.items():
        sub = commands.add_parser(name, help=tool.description, description=tool.description,
                                  argument_default=argparse.SUPPRESS, allow_abbrev=False)
        for key, spec in tool.schema()["properties"].items():
            position = key in tool.positional or key == "bundle"
            label = key if position else "--" + key.replace("_", "-")
            options = {"help": spec["description"]}
            if not position:
                options["required"] = key in tool.required
            if spec["type"] == "boolean":
                options["action"] = "store_true"
            else:
                options["type"] = cli_type(spec)
                if spec["type"] == "object":
                    options["metavar"] = "JSON_OR_@FILE"
                if "enum" in spec:
                    options["choices"] = spec["enum"]
            sub.add_argument(label, **options)
    server = commands.add_parser("mcp", help="Serve stdio tools with an explicit local evidence root.")
    server.add_argument("--root", type=Path, required=True)
    server.add_argument("--outputs", type=Path, help="Allow creation of new reports and images in this directory.")
    server.add_argument("--executable", type=Path, help="Enable trusted LookDev run/replay tools.")
    server.add_argument("--ffmpeg", type=Path, help="Enable movie output with this encoder.")
    server.add_argument("--ctl", type=Path)
    server.add_argument("--pid", type=int)
    server.add_argument("--session")
    server.add_argument("--allow-control", action="store_true", help="Enable live changes in the pinned engine.")
    return root


def main():
    try:
        opts = vars(parser().parse_args())
        name = opts.pop("command")
        pretty = opts.pop("pretty")
        if name == "mcp":
            from AgentDebug.Server import serve
            return serve(**opts)
        from AgentDebug.Commands import execute
        result = execute(name, opts)
        message = encode(result, pretty)
        if len(message.encode()) > MIB:
            raise Problem("BudgetExceeded", "Reply exceeds 1 MiB. Request fewer rows or a narrower query.")
        sys.stdout.buffer.write(message.encode() + b"\n")
        return {"failed": 1, "inconclusive": 3, "error": 2}.get(result["status"], 0)
    except Exception as exc:
        result = response_error(exc)
        stream = sys.stderr if sys.argv[1:2] == ["mcp"] or sys.argv[1:3] == ["--pretty", "mcp"] else sys.stdout
        stream.buffer.write(encode(result).encode() + b"\n")
        return 3 if result["status"] == "inconclusive" else 2


if __name__ == "__main__":
    sys.exit(main())
