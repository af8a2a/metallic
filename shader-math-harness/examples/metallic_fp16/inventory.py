"""Index source-level binary16 operations, typed images and host format evidence."""
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SHADERS = ROOT / "Shaders"
FORMATS = ROOT / "External/slang/include/slang-image-format-defs.h"
SUFFIXES = {".slang", ".hlsl", ".hlsli", ".h", ".glsl", ".comp", ".frag", ".vert", ".shader"}
CAST = re.compile(r"\b(?:f32tof16|f16tof32|packHalf2x16(?:FromFloat)?|unpackHalf2x16(?:ToFloat)?|"
                  r"quantizeToF16|OpQuantizeToF16|OpPackHalf2x16|OpUnpackHalf2x16)\b", re.I)
TYPE = re.compile(r"(?<![%\w])(?:half(?:[1-4](?:x[1-4])?)?|float16_t[1-4]?|min16float[1-4]?|"
                  r"half_float[1-4]?|f16vec[234])\b")
IMAGE = re.compile(r"_Texture\s*<[^;>]*,\s*(\d+)\s*>")
HOST = re.compile(r"\b(?:VK_FORMAT_|Format::)(?:R16(?:G16(?:B16(?:A16)?)?)?|RG16|RGB16|RGBA16)_?S?FLOAT\b", re.I)
PREP = re.compile(r"\b(?:radiosityQuantizeForRenderTarget|quantizeHistoryLighting)\s*\(")
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def code(path):
    # Preserve source line numbers for the evidence links.
    return COMMENT.sub(lambda m: "\n" * m[0].count("\n"), path.read_text(encoding="utf-8-sig", errors="replace"))


def collect():
    formats = re.findall(r"^SLANG_FORMAT\((\w+)", FORMATS.read_text(), re.M)
    roots = [(SHADERS, SUFFIXES), (ROOT / "Asset/Materials", SUFFIXES),
             (ROOT / "tests", SUFFIXES - {".h"})]
    inventory, scanned = {}, {}
    for folder, extensions in roots:
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        scanned[folder.relative_to(ROOT).as_posix()] = len(files)
        for path in files:
            hits = []
            clean = code(path)
            integer_half = bool(re.search(r"\buint\s+half\s*=",clean))
            for i, line in enumerate(clean.splitlines(), 1):
                tags = []
                if CAST.search(line):
                    tags.append("显式转换或打包")
                # 'half' also occurs as an integer loop index. Percent-prefixed SPIR-V names
                # are excluded by TYPE, while half vectors and conversion calls still match.
                types = re.sub(r"\bhalf\b(?!\s*\()", "", line) if integer_half else line
                if TYPE.search(types):
                    tags.append("精度别名声明" if "#define half_float" in line or "typedef" in line else "原生半精度")
                if PREP.search(line):
                    tags.append("存储前抖动或准备")
                for match in IMAGE.finditer(line):
                    fmt = formats[int(match[1])]
                    if fmt in {"r16f", "rg16f", "rgba16f"}:
                        tags.append("图像格式 " + fmt.upper())
                if re.search(r'(?:image_format|format)\s*\(\s*"(?:r|rg|rgba)16f"', line, re.I):
                    tags.append("半精度图像格式")
                if tags:
                    hits.append(dict(line=i, tags=tags, text=line.strip()))
            if hits:
                inventory[path.relative_to(ROOT).as_posix()] = hits
    host, modules = {}, {}
    for path in sorted((ROOT / "Source/Runtime/Render").rglob("*")):
        if path.suffix not in {".cpp", ".h", ".hpp"}:
            continue
        lines = code(path).splitlines()
        matches = [(n, line.strip()) for n, line in enumerate(lines, 1) if HOST.search(line)]
        if matches:
            key=path.relative_to(ROOT).as_posix()
            host[key] = matches
            names={m[1] for line in lines for m in re.finditer(r'"((?:Features|Modules|Interop)/[\w/]+)(?:\.slang)?"',line)}
            modules[key]=sorted("Shaders/"+name+".slang" for name in names if (SHADERS/(name+".slang")).is_file())
    return dict(scanned=scanned, files=inventory, host=host, host_modules=modules)
