"""Pair numbered SDR render captures and export lossless RGB and a comparison video."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from PIL import Image


def find_frames(directory, prefix):
    pattern = re.compile(re.escape(prefix) + r"([0-9]+)\.png", re.IGNORECASE)
    frames = {}
    for path in directory.iterdir():
        match = pattern.fullmatch(path.name)
        if path.is_file() and match:
            index = int(match[1])
            if index in frames:
                raise ValueError(f"Duplicate frame {index} in {directory}")
            frames[index] = path
    if not frames:
        raise ValueError(f"No {prefix}<frame>.png files in {directory}")
    return frames


def read_rgb(path):
    with path.open("rb") as source:
        header = source.read(26)
        png_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
        rgb8, rgba8 = b"\x08\x02", b"\x08\x06"
        if not header.startswith(png_header) or header[24:26] not in (rgb8, rgba8):
            raise ValueError(f"Expected 8-bit RGB or RGBA PNG: {path}")
        with Image.open(source) as image:
            return image.convert("RGB")


def resolve_ffmpeg(requested):
    if requested:
        return requested
    if executable := shutil.which("ffmpeg"):
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise ValueError("FFmpeg is required. Pass --ffmpeg or make it available on PATH.") from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def archive(ffmpeg, frames, indices, extent, fps, output):
    width, height = extent
    command = [*ffmpeg, "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
               "-an", "-fps_mode", "passthrough", "-c:v", "ffv1", "-g", "1", "-pix_fmt", "bgr0", str(output)]
    digest = hashlib.sha256()
    all_black = True
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in indices:
            path = frames[index]
            image = read_rgb(path)
            if image.size != extent:
                raise ValueError(f"Frame {path} has extent {image.size}, expected {extent}")
            pixels = image.tobytes()
            if index == indices[0]:
                first = pixels
            digest.update(pixels)
            all_black = all_black and image.getbbox() is None
            encoder.stdin.write(pixels)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)

    decoded_hash = subprocess.run(
        [*ffmpeg, "-i", str(output), "-map", "0:v:0", "-fps_mode", "passthrough",
         "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "hash", "-hash", "sha256", "pipe:1"],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout.strip()
    if decoded_hash != f"SHA256={digest.hexdigest()}":
        raise ValueError(f"Decoded RGB differs from input frames: {output}")
    return dict(file=output.name, rgbSHA256=digest.hexdigest(), allFramesBlack=all_black,
                firstLastIdentical=first == pixels, inputs=[str(frames[i]) for i in indices])


def ffmpeg_progress(ffmpeg, arguments):
    progress = subprocess.run(
        [*ffmpeg, "-progress", "pipe:1", *arguments], check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    return dict(line.split("=", 1) for line in progress.splitlines() if "=" in line)


def encode_preview(ffmpeg, a, b, count, fps, gain, output):
    filters = "[0:v]format=gbrp[a];[1:v]format=gbrp[b];"
    if gain:
        filters += ("[a]split[a0][ad];[b]split[b0][bd];"
                    f"[ad][bd]blend=all_expr='min(255,abs(A-B)*{gain})'[diff];"
                    "[a0][b0][diff]hstack=inputs=3[stack];")
    else:
        filters += "[a][b]hstack=inputs=2[stack];"
    filters += (f"[stack]settb=1/{fps},setpts=N,pad=ceil(iw/2)*2:ceil(ih/2)*2,"
                "scale=out_color_matrix=bt709,format=yuv420p[out]")
    encode = ffmpeg_progress(ffmpeg,
        ["-n", "-i", str(a), "-i", str(b), "-filter_complex_threads", "1",
         "-filter_complex", filters, "-map", "[out]", "-frames:v", str(count),
         "-r", str(fps), "-fps_mode", "cfr", "-an", "-c:v", "libx264", "-crf", "14",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
         "-movflags", "+faststart", str(output)],
    )
    if encode.get("dup_frames") != "0" or encode.get("drop_frames") != "0":
        raise ValueError(f"The preview encoder did not preserve the input frame sequence: {output}")
    decoded = ffmpeg_progress(ffmpeg,
        ["-i", str(output), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "null", "-"],
    )
    if int(decoded.get("frame", "0")) != count:
        raise ValueError(f"Expected {count} decoded frames: {output}")


def compare(args):
    if args.fps <= 0 or args.diff_gain < 0:
        raise ValueError("Use a positive FPS and a nonnegative difference gain")
    a = find_frames(args.a.resolve(), args.prefix_a)
    b = find_frames(args.b.resolve(), args.prefix_b)
    indices = sorted(a)
    if a.keys() != b.keys() or indices[-1] - indices[0] + 1 != len(indices):
        raise ValueError("A and B must contain identical, contiguous frame indices")

    ffmpeg = [resolve_ffmpeg(args.ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror"]
    extent = read_rgb(a[indices[0]]).size
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    arm_a = archive(ffmpeg, a, indices, extent, args.fps, output / "A.mkv")
    arm_b = archive(ffmpeg, b, indices, extent, args.fps, output / "B.mkv")
    encode_preview(ffmpeg, output / "A.mkv", output / "B.mkv", len(indices), args.fps,
                   args.diff_gain, output / "comparison.mp4")
    manifest = dict(width=extent[0], height=extent[1], fps=args.fps, frames=indices,
                    diffGain=args.diff_gain, A=arm_a, B=arm_b, preview="comparison.mp4")
    (output / "comparison.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output / "comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path, help="Directory containing A's numbered PNG capture frames")
    parser.add_argument("b", type=Path, help="Directory containing B's numbered PNG capture frames")
    parser.add_argument("--prefix-a", default="frame-")
    parser.add_argument("--prefix-b", default="frame-")
    parser.add_argument("--fps", type=int, required=True, help="Playback frames per second")
    parser.add_argument("--diff-gain", type=int, default=8, help="Use 0 for a two-panel comparison")
    parser.add_argument("--output", type=Path, required=True, help="New directory for archives and preview")
    parser.add_argument("--ffmpeg", help="FFmpeg executable. Defaults to PATH or imageio-ffmpeg.")
    try:
        compare(parser.parse_args())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
