"""Scalar slices of the Metallic paths. Keep the input units and reference explicit."""
from dataclasses import dataclass
import math
import re
import struct

from inventory import ROOT


DF = "Shaders/Features/DistanceField/"
MOD = "Shaders/Modules/"
ENV = "Shaders/Features/Environment/"
NRD = "Shaders/Interop/Denoising/NRD/"
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def grid(a, b, n=8192):
    return [f32(a + (b-a)*i/n) for i in range(n+1)]


def fn(file, name):
    src = (ROOT / file).read_text(encoding="utf-8")
    match = re.search(r"^(?:(?:public|internal) )?(?:float[234]?|uint[234]?|half[234]?) "
                      + name + r"\([^;{}]*?\)\s*\{", src, re.M)
    if not match:
        raise ValueError(f"{name} missing from {file}")
    start, depth = match.end(), 1
    for pos in range(start, len(src)):
        depth += (src[pos] == "{") - (src[pos] == "}")
        if depth == 0:
            return src[match.start():pos+1] + "\n"
    raise ValueError(name)


def halfbits(x):
    return int.from_bytes(struct.pack("<e", x), "little")


def unhalf(k):
    return struct.unpack("<e", k.to_bytes(2, "little"))[0]


def ident(x):
    return x


@dataclass
class Case:
    key: str
    title: str
    sites: list
    detail: str
    inputs: list
    shader: str
    oracle: object = ident
    check: object = None  # independent expected GPU candidate for an additional oracle run


def wrap(base, candidate, helpers=""):
    return (helpers + "\nfloat baseline(float x) { " + base + " }\n"
            + "float candidate(float x) { " + candidate + " }\n")


def cases():
    unit = grid(0, 1, 16384)
    signed = grid(-1, 1, 16384)
    hdr = sorted(set(grid(0, 65504) + [2**-25, 2**-24, 65504, 65519, 65519.99609375, 65520, 65520.00390625, 65536, 100000]))
    finite = sorted(set(grid(-65504, 65504, 16384) + [-100000, 100000, -65520, 65520, 0.125]))
    small = sorted(set(unit + [f32(2**(k/16)) for k in range(-32*16, -8*16+1)]))
    const = "return x;"
    rt = "return f16tof32(f32tof16(x));"
    cap = lambda x: min(65504.0, max(-65504.0, x))
    half = lambda x: unhalf(halfbits(x))
    depth = MOD+"LumenScreenTrace.slang"
    mesh = DF+"LumenMeshSDFCulling.slang"
    temporal = DF+"LumenTemporalGather.slang"
    vis = MOD+"VisibilityBufferLighting.slang"
    reflection = DF+"LumenReflection.slang"
    lights = MOD+"VolumetricFogPunctual.slang"
    sharc = MOD+"SHARC/Cache.slang"
    radiosity = DF+"LumenRadiosityIntegrate.slang"
    probe = DF+"LumenRadianceCacheTrace.slang"
    forward = fn(depth, "roundUpScreenTraceDepth")
    next_z = lambda x: unhalf(halfbits(x)+1)
    yield Case("hzb-once","HZB 最近深度 · 单次上偏",[(depth,"public float roundUpScreenTraceDepth"),(DF+"LumenScreenTraceSetup.slang","maxDeviceZ = roundUp")],
               "device Z ∈ [0,1]。FP32 基线保留原深度，候选保留生产路径的保守上偏。另用二进制半精度位序校验方向与步数。", unit,
               wrap(const,"return roundUpScreenTraceDepth(x);",forward),check=next_z)
    yield Case("hzb-twice","Mesh SDF 剔除 · 双次上偏",[(mesh,"float roundUpClosestDeviceZ"),(mesh,"if (mip >= 4u)")],
               "重放 mip ≥ 4 分支的两次 roundUp。误差指标以原始 device Z 为参考，有意偏置另行校验。",unit,
               wrap(const,"return roundUpClosestDeviceZ(roundUpClosestDeviceZ(x));",fn(mesh,"roundUpClosestDeviceZ")),check=lambda x: next_z(next_z(x)))
    yield Case("deferred","Deferred 漫反射权重 · ACEScg 专化",[(vis,"float deferredPrecisionRoundTrip"),(vis,"bool useFP16Precision ="),("Source/Runtime/Render/Core/ShaderRequests.h","bool deferredFloat16 =")],
               "材质 class 1 的 diffuseWeight。比较同一运行时专化参数关闭和开启，输入已饱和到 [0,1]。",unit,
               wrap("return deferredPrecisionRoundTrip(x,false);","return deferredPrecisionRoundTrip(x,true);",fn(vis,"deferredPrecisionRoundTrip")),check=half)
    yield Case("rec709","Deferred 镜面权重补量 · Rec.709 变体",[(MOD+"Core/WorkingColor.slang","public typedef half3"),(vis,"(DeferredColor(1.0) - specularWeight)")],
               "固定 baseColor、diffuseWeight 为 1，取一个颜色通道，扫描饱和后的 specularWeight。编译条件为非 ACEScg 且 METALLIC_DEFERRED_FP16 开启。",
               unit,wrap("return 1.0f - x;","return float(half(1) - half(x));"),lambda x: 1-x)
    # Same nine reads and two-moment arithmetic as the interior 3x3 AO kernel.
    def variance(t, name):
        return f"""
float {name}(float v) {{
    {t} x = {t}(v), sum = x, sq = x*x, weight = 1;
    for (int i=0; i<8; ++i) {{ sum += x; sq += x*x; weight += 1; }}
    {t} mean = sum/weight, m2 = sq/weight;
    return float(sqrt(max(m2 - mean*mean, {t}(0))));
}}
"""
    yield Case("ao-variance","短程 AO · 3×3 恒定邻域标准差",[(temporal,"ShortRangeAONeighborhood getShortRangeAONeighborhood"),(temporal,"half4 variance =")],
               "启用 METALLIC_LUMEN_SHORT_RANGE_AO。取内区同一分量，中心与八邻点均为 x，按源码顺序累加九次。数学标准差恒为 0。",
               unit,variance("float","baseline")+variance("half","candidate"),lambda x:0.)
    # Use the production function unmodified on a slice of its legal vector inputs.
    ao = fn(temporal,"weightedAverageShortRangeAO")
    args = "(x, 0.25, 0.75, 1.0, {t}4(0.1, 0.2, 0.3, 0.4)).x;"
    yield Case("ao-filter","短程 AO · 历史四点加权",[(temporal,"half4 weightedAverageShortRangeAO")],
               "扫描第一个 AO 样本，其余三个固定 0.25、0.75、1。权重固定 0.1、0.2、0.3、0.4，各分量使用同值。",
               unit,wrap("return weights32"+args.format(t="float"),"return weightedAverageShortRangeAO"+args.format(t="half"),
                         ao+ao.replace("half","float").replace("weightedAverageShortRangeAO","weights32")),lambda x:.1*x+.675)
    yield Case("reflection","反射最大追踪距离 · 米",[(reflection,"float reflectionQuantizedMaxDistance"),(DF+"LumenReflectionSchedule.slang","const float maxTraceDistanceCm = f16tof32")],
               "x 以米计，转换成厘米，两侧都执行生产上限 65504 cm。参考值是限幅后的米数，误差包含厘米往返。",
               sorted(set(grid(0,700,32768)+[655,655.04,655.2])),wrap("return min(x*100.0f,65504.0f)*0.01f;",
               "return reflectionQuantizedMaxDistance(min(x*100.0f,65504.0f));",fn(reflection,"reflectionQuantizedMaxDistance")),lambda x:min(x,655.04))
    yield Case("motion","运动探针 · 分类翻转",[(DF+"LumenScreenProbeGather.slang","const float probeWorldSpeed =")],
               "启用快速光照更新。x 是传给编码器的位移长度（cm），固定命中速度项 1000 cm、receiver.w=1 m。输出为源码阈值判断的 0 或 1。",
               grid(998,1002),wrap("return abs(x-1000.0f)/100.0f > 0.005f;",
               "float s=f16tof32(f32tof16(x)&0x7ffeu); return abs(s-1000.0f)/100.0f > 0.005f;"),
               lambda x:float(abs(x-1000)>.5),lambda x:float(abs(unhalf(halfbits(x)&0x7ffe)-1000)>.5))
    yield Case("probe-pdf","探针重要性 · 归一化 PDF",[(DF+"LumenScreenProbeImportance.slang","f16tof32(f32tof16(pdf / max")],
               "固定 sumPdf=1。均匀扫描 [0,1]，另在 2⁻³² 至 2⁻⁸ 间按对数加点，观察弱方向。",small,wrap(const,rt),check=half)
    yield Case("probe-sh","探针 BRDF · 带符号 SH 分量",[(MOD+"LumenProbeImportance.slang","brdfPdf.v0 = f16tof32")],
               "取一个分量，固定归一化样本数 8。x 代表该分量的累加和，扫描 [−8,8]。",grid(-8,8,16384),
               wrap("return x*(1.0f/8.0f);","return f16tof32(f32tof16(x*(1.0f/8.0f)));"),lambda x:x/8,lambda x:half(x/8))
    yield Case("fog-hdr","体积雾 · 未钳制的强度或自发光",[(lights,"float intensity = hasShadow"),(ENV+"VolumetricFog.slang","float3 emissive = p.localFog.emissive")],
               "未投影阴影的光强（cd），常量自发光分量有同样的往返。分别测有限域和 65520 附近的压力点；指标在转换处读回。",
               hdr,wrap(const,rt))
    yield Case("radiance-atlas","辐射缓存 · 原始探针打包",[(probe,"uint2 packRadianceDepth"),(probe,"float4 unpackRadianceDepth")],
               "取 radiance.x，绿色、蓝色和深度固定为 0。生产数据路径使用两个 uint，直接打包。包含 HDR 边界压力点。",
               hdr,wrap(const,"return unpackRadianceDepth(packRadianceDepth(float3(x,0,0),0)).x;",fn(probe,"packRadianceDepth")+fn(probe,"unpackRadianceDepth")))
    sh = fn(radiosity,"packRadiositySH")+fn(radiosity,"unpackRadiositySH")
    yield Case("radiosity-sh","Radiosity · SH 系数限幅打包",[(radiosity,"uint2 packRadiositySH"),(MOD+"LumenRadiosity.slang","kRadiosityMaxHalfFloat =")],
               "比较同样限幅的 FP32 和打包后的一个 SH 分量。含正负越界探针，参考以 [−65504,65504] 限幅。",finite,
               wrap("return clamp(x,-65504.0f,65504.0f);","return unpackRadiositySH(packRadiositySH(float4(x,0,0,0))).x;",
                    "static const float kRadiosityMaxHalfFloat = 65504;\n"+sh),cap,lambda x:half(cap(x)))
    yield Case("sharc","SHARC · 体素辐射量",[(sharc,"internal SHARCPackedData sharcPackVoxelData"),(MOD+"SHARC/Cache.slang","internal uint sharcPackFloat16(float"),("Shaders/ThirdParty/RadianceCache/Sharc/SharcCommon.h","uint SharcPackFloat16(float")],
               "使用 Slang 路径中的单通道编解码与生产限幅。比较相同限幅后的参考，含带符号颜色。随附 HLSL 对应实现另列。",
               finite,wrap("return clamp(x,-65504.0f,65504.0f);","return sharcUnpackFloat16(sharcPackFloat16(clamp(x,-65504.0f,65504.0f)));",
                           fn(sharc,"sharcPackFloat16")+fn(sharc,"sharcUnpackFloat16")),cap,lambda x:half(cap(x)))
    yield Case("fog-rotation","局部雾 · 旋转基向量分量",[(ENV+"LocalFogVolumes.slang","float3 x = f16tof32"),("Source/Runtime/Render/Environment/LocalFogVolumePacking.cpp","uint32_t packHalf2(")],
               "CPU 写入 two-half 字，GPU 解码旋转行。用同位布局在 GPU 重放编码器，取有符号的单个分量。",signed,
               wrap(const,"uint packed=f32tof16(x) | (f32tof16(1.0f)<<16); return f16tof32(packed&0xffffu);"),check=half)
    yield Case("fog-blue","局部雾 · 11/11/10 蓝通道",[(ENV+"LocalFogVolumes.slang","float3 unpackFog111110"),("Source/Runtime/Render/Environment/LocalFogVolumePacking.cpp","uint32_t packFloat111110")],
               "复现 CPU 蓝通道打包并调用生产解码。该通道在 half 编码后又去掉 5 个低位，单列为混合格式。",unit,
               wrap(const,"uint rgb=(f32tof16(x)>>5)&0x3ffu; return unpackFog111110(rgb).z;",fn(ENV+"LocalFogVolumes.slang","unpackFog111110")),check=lambda x:unhalf(halfbits(x)&0x7fe0))
    yield Case("reblur","NRD REBLUR · 曲率历史",[(NRD+"REBLUR_Common.hlsli","uint PackData2("),(NRD+"REBLUR_TemporalAccumulation.slang","= PackData2("),(NRD+"REBLUR_TemporalStabilization.slang","= UnpackData2(")],
               "隔离历史字高 16 位的有符号曲率，低 16 位设置其他字段。取 [−1,1] 的测试切片。",signed,
               wrap(const,"uint p=0x55aau | (f32tof16(x)<<16); return f16tof32(p>>16);"),check=half)
    dither=fn(MOD+"LumenRadiosity.slang","radiosityQuantizeForRenderTarget")
    yield Case("dither","Radiosity · 抖动后历史交接",[(MOD+"LumenRadiosity.slang","public float3 radiosityQuantizeForRenderTarget"),(radiosity,"texelRadiance = float3(unpackHalf2x16ToFloat")],
               "抖动固定 0.75，先调用生产抖动函数，再转换一个历史通道。两侧都加相同抖动，误差只计最终存储舍入。",
               grid(1,2),wrap("return radiosityQuantizeForRenderTarget(float3(x),0.75).x;",
               "float y=radiosityQuantizeForRenderTarget(float3(x),0.75).x; return unpackHalf2x16ToFloat(packHalf2x16(float2(y,0))).x;",
               "static const float kRadiosityMaxHalfFloat=65504;\n"+dither),lambda x:x+.75*2**(math.floor(math.log2(x))-10))
