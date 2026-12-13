"""Exercise LookDev recording and decode both formats with the requested FFmpeg."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def run(executable, *args, error=None):
    result = subprocess.run([executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=420, text=True, encoding="utf-8", errors="replace")
    if error is not None:
        if result.returncode != 1 or error not in result.stdout or '"event":"LookDevRecord"' in result.stdout:
            raise RuntimeError(f"Expected rejection of {args} with '{error}': {result.stdout[-2000:]}")
    elif result.returncode:
        raise RuntimeError(f"{args} failed ({result.returncode}): {result.stdout[-2000:]}")
    return result.stdout


def check_arguments(executable, directory):
    if "--record" not in run(executable, "--help"):
        raise RuntimeError("Missing --record help")
    clip = directory / "test.mp4"
    run(executable, "--fps", "25", error="require --record")
    run(executable, "--record", directory / "test.avi", error=".mp4 or .gif")
    run(executable, "--record", directory / "test.gif", "--fps", "60", error="GIF requires")
    run(executable, "--record", clip, "--width", "257", error="even")
    run(executable, "--record", clip, "--capture", directory / "still.ppm", error="cannot be combined")
    for flag, value in [("--fps", "0"), ("--frames", "0"), ("--frames", "4bad"),
                        ("--warmup", "-1"), ("--orbit-degrees", "nan"), ("--height", "4294967297")]:
        run(executable, "--record", clip, flag, value, error=f"Invalid {flag}")
    if list(directory.iterdir()):
        raise RuntimeError("Invalid commands left files behind")


def check_recording(executable, ffmpeg, directory):
    scene = ["--sample", "cornell-box-path-tracing", "--width", "256", "--height", "192"]
    clip = directory / "failure.mp4"
    run(executable, *scene, "--record", clip, "--ffmpeg", directory / "missing-encoder",
        error="Cannot start FFmpeg")
    if list(directory.iterdir()):
        raise RuntimeError("Failed encoder startup left a partial recording")

    still = directory / "still.ppm"
    run(executable, *scene, "--capture", still, "--frames", "3")
    header = b"P6\n256 192\n255\n"
    if not still.read_bytes().startswith(header) or still.stat().st_size != len(header) + 256 * 192 * 3:
        raise RuntimeError("Invalid single-frame capture")

    for extension in ("mp4", "gif"):
        clip = directory / "take 01" / f"test.{extension}"
        args = [*scene, "--record", clip, "--ffmpeg", ffmpeg, "--warmup", "2",
                "--frames", "8", "--fps", "10", "--orbit-degrees", "-15"]
        log = run(executable, *args)
        receipts = [json.loads(line) for line in log.splitlines() if line.startswith("{") and "LookDevRecord" in line]
        expected = dict(event="LookDevRecord", frames=8, fps=10, width=256, height=192,
                        format=extension, warmup=2, orbitDegrees=-15, file=str(clip))
        if len(receipts) != 1 or not expected.items() <= receipts[0].items():
            raise RuntimeError(f"Invalid recording receipt: {receipts}")
        if Path(f"{clip}.part").exists():
            raise RuntimeError("Staging directory not cleaned up")
        # Decode every frame without frame-rate conversion. Check both the timeline and actual pixels.
        decoded = run(ffmpeg, "-v", "error", "-xerror", "-i", clip, "-map", "0:v:0",
                      "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "framehash", "-")
        rows = [line.split(",") for line in decoded.splitlines() if not line.startswith("#")]
        if ("#dimensions 0: 256x192" not in decoded or "#tb 0: 1/10" not in decoded or
                [int(row[2]) for row in rows] != list(range(8)) or rows[0][-1] == rows[-1][-1]):
            raise RuntimeError(f"Unexpected {extension} frames: {decoded}")
        contents = clip.read_bytes()
        if extension == "gif" and b"NETSCAPE2.0\x03\x01\x00\x00" not in contents:
            raise RuntimeError("GIF does not loop indefinitely")
        run(executable, *args, error="file already exists")
        if clip.read_bytes() != contents:
            raise RuntimeError(f"Overwrote {clip}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--arguments-only", action="store_true")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lookdev-record-") as tmp:
        check_arguments(args.executable.resolve(), Path(tmp))
        print("LookDev recording arguments passed")
        if not args.arguments_only:
            if not args.ffmpeg:
                parser.error("Pass --ffmpeg or install FFmpeg on PATH for GPU recording tests")
            check_recording(args.executable.resolve(), args.ffmpeg, Path(tmp))
            print("LookDev PPM, MP4 and GIF smoke passed")


if __name__ == "__main__":
    main()
