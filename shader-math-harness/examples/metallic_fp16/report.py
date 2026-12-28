"""Offline overview linking each finding to its source, inputs and GPU measurements."""
from collections import defaultdict
from html import escape
from pathlib import Path
import os
from urllib.parse import quote

from inventory import ROOT
from cases import cases


NOTES = {
    "LumenGlobalTracing.slang":"追踪辐射的 RGBA16F 写目标。",
    "LumenMeshSDFCulling.slang":"closest device Z 上偏，深 mip 可上偏两次。furthest 值单次舍入。",
    "LumenRadianceCacheTrace.slang":"两个 uint 保存 RGB 与深度或历史计数。另有类型化辐射图像。",
    "LumenRadiosityIntegrate.slang":"SH 系数限幅后打包，持久图集交接包含抖动与半精度往返。",
    "LumenRadiosityTrace.slang":"调用 radiosityQuantizeForRenderTarget，使用模块声明的 RadiosityImage。",
    "LumenReflection.slang":"光线方向、锥角、厘米命中距离和最大追踪距离使用不同转换位置。",
    "LumenReflectionSchedule.slang":"排程路径同步执行厘米上限和半精度最大距离编码。",
    "LumenSceneVisualize.slang":"可视化用 RGBA16F 图像。",
    "LumenScreenProbeFilter.slang":"SHDirectionalImage 为 RGBA16F，同文件的 ProbeIrradianceImage 为打包的 11/11/10。",
    "LumenScreenProbeGather.slang":"快速光照更新启用时量化位移并清除最低位，随后判定移动；另有 RGBA16F 图像类型。",
    "LumenScreenProbeImportance.slang":"把归一化光照 PDF 经过 half 再保存到 float 缓冲区。",
    "LumenTemporalGather.slang":"短程 AO 变体的组共享 half4、统计、滤波和历史交接；历史抖动有独立开关。",
    "SurfaceCacheCapture.slang":"Lighting 图像为 RGBA16F，Depth 类型参数 13 对应该版 Slang 的 r16。",
    "LocalFogVolumes.slang":"读取 CPU 打包的半精度旋转行；颜色与密度借半精度指令解码混合 11/11/10 格式。",
    "VolumetricFog.slang":"无局部雾自发光纹理时，对常量 RGB 作显式往返。最终散射写出另有非有限值处理。",
    "Common.hlsli":"NRD 的 half_float 别名在 __hlsl_dx_compiler 分支为 float16_t，另一分支为 float。扫描仅命中别名定义。",
    "REBLUR_Common.hlsli":"REBLUR 历史字高 16 位为曲率，另有其他整数和标志字段。",
    "WorkingColor.slang":"默认 ACEScg 下 BoundedEnergyColor/Input 为 FP32，另一工作空间分支为 half3/half。",
    "LumenProbeImportance.slang":"BRDF 的三组 SH 分量先在 FP32 做归一化，再显式舍入。",
    "LumenRadiosity.slang":"定义 RGBA16F 图像及十位尾数抖动。抖动步骤本身仍是 FP32。",
    "LumenScreenTrace.slang":"最近深度取半精度编码的后继值，属于有意的保守偏置。",
    "Cache.slang":"SHARC 的 Slang 路径将辐射和样本数限幅至半精度有限范围再保存。",
    "VisibilityBufferLighting.slang":"按工作空间、静态宏和运行时专化选择原生 half 或标量显式往返。",
    "VolumetricFogPunctual.slang":"无阴影点光源的强度经过半精度往返，有阴影分支使用原强度。",
    "SharcCommon.h":"随附的 SHARC HLSL 编解码实现。生产 Slang 与此文件独立计入源码清单。",
    "SphericalHarmonicsProbe.slang":"测试 shader 的 half 系数泛型编译覆盖。",
}


def render(out,inventory,results,images):
    def link(target,label):
        rel=quote(Path(os.path.relpath(target,out)).as_posix(),safe="/")
        return f'<a href="{rel}">{escape(label)}</a>'
    def source(path,n):
        return link(ROOT/path,f"{Path(path).name}:{n}")
    def at(path,anchor):
        lines=(ROOT/path).read_text(encoding="utf-8-sig").splitlines()
        return source(path,next(i for i,l in enumerate(lines,1) if anchor in l))
    def table(headers,rows,*,labelledby=None,label=None):
        if labelledby and labelledby.strip():
            aria=f' aria-labelledby="{escape(labelledby.strip(),quote=True)}"'
        elif label and label.strip():
            aria=f' aria-label="{escape(label.strip(),quote=True)}"'
        else:
            raise ValueError("table() requires a non-empty labelledby or label")
        return (f'<div class="scroll" tabindex="0" role="region"{aria}><table><thead><tr>'+''.join(f"<th>{h}</th>" for h in headers)+
                '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+
                '</tbody></table></div>')
    def section(name,body,heading_id=None):
        attr=f' id="{escape(heading_id,quote=True)}"' if heading_id else ''
        return f'<section><h2{attr}>{name}</h2>{body}</section>'
    def num(v):
        return "—" if v is None else f"{v:.7g}"
    ca=list(cases())
    by_file=defaultdict(list)
    card=[]
    methods=[]
    for c in ca:
        r=results[c.key]
        case_link=link(out/"cases"/r["file"],c.title)
        for path,_ in c.sites:
            if case_link not in by_file[path]: by_file[path].append(case_link)
        card.append([case_link,f'{r["n"]:,}',f'{r["loss"]:,}',num(r["rmse"][0]),num(r["rmse"][1]),
                     num(r["maximum"][1]),str(r["nonfinite"])])
        methods.append(f'<details><summary>{escape(c.title)}</summary><p>{escape(c.detail)}</p><p>'+
                       " · ".join(at(path,k) for path,k in c.sites)+'</p><p>'+
                       " · ".join([link(out/"cases"/(c.key+".slang"),"测试 shader"),
                                   link(out/"cases"/(c.key+".csv"),"输入与参考值"),case_link]+
                                  ([link(out/"cases"/r["control"],"独立编码参考校验")] if "control" in r else []))+'</p></details>')
    files=inventory["files"]
    prod={p:h for p,h in files.items() if p.startswith("Shaders/")}
    groups=[("Features 与 Modules", [p for p in prod if p.startswith(("Shaders/Features/","Shaders/Modules/"))]),
            ("Interop 与随附 ThirdParty",[p for p in prod if p.startswith(("Shaders/Interop/","Shaders/ThirdParty/"))]),
            ("测试 shader",[p for p in files if p.startswith("tests/")])]
    inventory_html=""
    for idx,(name,paths) in enumerate(groups,1):
        matrix=[]
        for p in paths:
            hits=files[p]
            tags=sorted({t for h in hits for t in h["tags"]})
            lines="".join(f"<li><code>{h['line']}　{escape(h['text'])}</code></li>" for h in hits)
            detail=f'<details><summary>{len(hits)} 行</summary><ul>{lines}</ul></details>'
            matrix.append([source(p,hits[0]["line"]),escape("、".join(tags)),escape(NOTES.get(Path(p).name,"见源码命中行。")),
                           "<br>".join(by_file[p]) or "源码盘点",detail])
        group_id=f"inventory-group-{idx}"
        inventory_html+=f'<h3 id="{group_id}">{name} · {len(paths)} 个文件</h3>'+table(["定义所在文件","证据类型","用途与条件","关联用例","原文"],matrix,labelledby=group_id)

    representative=[
        ("延迟材质光照","Shaders/Features/VisibilityBuffer/VisibilityBufferDeferred.slang","import VisibilityBufferLighting",
         "Source/Runtime/Render/Core/ShaderRequests.h","deferredPrecisionSpecializationValue","ACEScg 原生变体可通过专化常量选择权重舍入。"),
        ("SHARC 缓存维护","Shaders/Features/PathTracing/SceneSharcMaintenance.slang","sharcResolveEntry(entryIndex",
         "Shaders/Modules/SHARC/Cache.slang","= sharcPackVoxelData(","resolve 写入限幅后的半精度数据。"),
        ("SHARC 路径查询","Shaders/Modules/OpenPBRPathTracing/OpenPBRRadianceCache.slang","= sharcGetVoxelData(",
         "Shaders/Modules/SHARC/Cache.slang","radianceXY = sharcUnpackFloat16Pair","OpenPBR 从缓存解包辐射。"),
        ("屏幕追踪 HZB","Shaders/Features/DistanceField/LumenScreenTraceSetup.slang","maxDeviceZ = roundUp",
         "Shaders/Modules/LumenScreenTrace.slang","public float roundUpScreenTraceDepth","最近深度保守上偏。"),
        ("REBLUR 稳定化","Shaders/Interop/Denoising/NRD/REBLUR_TemporalStabilization.slang","= UnpackData2(",
         "Shaders/Interop/Denoising/NRD/REBLUR_Common.hlsli","float curvature = f16tof32","读取积累阶段保存的曲率。"),
        ("调色 LUT","Shaders/Features/PostProcess/ColorGradingLUT.slang","lut[id] =",
         "Source/Runtime/Render/RenderPass/BuiltinPass/ColorGradingLUTPass.cpp","lut.format = Format::RGBA16Sfloat","FP32 调色后写入 RGBA16F 3D LUT。"),
        ("大气透射与多重散射","Shaders/Features/Environment/Transmittance.slang","void transmittanceMain",
         "Source/Runtime/Render/Environment/AtmosphereResources.cpp","const auto format = request[0] >= 2","此资源创建分支的前两张 LUT 使用 RGBA16F。天空视图在此分支为 RGBA32F。"),
        ("体积雾","Shaders/Features/Environment/VolumetricFog.slang","writeScattering(id,",
         "Source/Runtime/Render/RenderPass/BuiltinPass/VolumetricFogPass.cpp",'output("scattering", Format::RGBA16Sfloat',"散射输出 RGBA16F。"),
        ("反射命中距离","Shaders/Features/DistanceField/LumenReflection.slang","resolveUniform(params.outputRayHitDistance)[pixel] =",
         "Source/Runtime/Render/RenderPass/BuiltinPass/LumenReflectionPass.cpp","rayHitDistance.format = Format::R16Sfloat","同一写入点同时涉及显式分支与附件格式。")]
    callers=table(["路径","调用或写点","实现或格式归属","说明"],[[name,at(p,k),at(q,l),note] for name,p,k,q,l,note in representative],labelledby="callers-heading")
    host=inventory["host"]
    hosts="".join('<details><summary>'+escape(p)+f' · {len(lines)} 行</summary>'+
                  ("<p>同文件显式引用的 shader 模块　"+" · ".join(link(ROOT/q,Path(q).stem) for q in inventory["host_modules"][p])+"</p>"
                   if inventory["host_modules"][p] else "")+"<ul>"+
                  "".join(f'<li>{source(p,n)}　<code>{escape(t)}</code></li>' for n,t in lines)+'</ul></details>' for p,lines in host.items())

    a=results["ao-variance"]; m=results["motion"]; fog=results["fog-hdr"]; img=images["formats"]["rgba16f"]
    intro=(f'<p class="metrics">{len(prod)} 个 shader 源文件有直接证据　·　{len(results)} 个数值用例　·　3 组纹理格式对照</p>'
           f'<p>{escape(next(iter(results.values()))["device"])} · precise</p>')
    conclusions=(f'<p><b>短程 AO。</b>3×3 恒定邻域的理论标准差为零。在 x = {a["examples"][0][1]} 处，'
                 f'FP32 输出 {a["examples"][0][3]}，半精度输出 {a["examples"][0][4]}。九次半精度累加后计算二阶矩之差，会把舍入误差放大成邻域宽度。</p>'
                 f'<p><b>探针移动判定。</b>在特意围绕阈值采样的 {m["n"]:,} 个输入中，{m["loss"]:,} 个布尔结果翻转。'
                 '0x7ffe 清除位移长度编码的符号位和最低尾数位，随后与命中速度作差。</p>'
                 f'<p><b>HDR 边界。</b>未钳制的雾强度和原始探针缓存，在测试点 65520 开始产生 +∞。每个用例的 {fog["n"]:,} 个输入中有 {fog["nonfinite"]} 个非有限输出。'
                 'SHARC 与 Radiosity SH 在相同边界先限幅，±100000 压力点也保持有限。雾用例测在转换点，散射输出端另有清理。</p>')
    if img["different"]:
        x,y,z=img["example"]
        conclusions+=(f'<p><b>显式舍入与真实图像写入。</b>例如 x = {x}，显式 pack 得到 {y}，直接写 RGBA16F 再回读得到 {z}。'
                      f'两条路径在 {img["n"]:,} 个输入上有 {img["different"]:,} 个结果不同。</p>')
    image_rows=[]
    for name,r in images["formats"].items():
        image_rows.append([link(out/"images"/(name+".slang"),name.upper()), f'{r["n"]:,}',f'{r["loss"]:,}',
                           num(r["maximum"]),num(r["rmse"]),f'{r["different"]:,}',
                           "全部相符" if r["matches_toward_zero"] else "部分不符"])
    image_text=('<p>补充探针与数值 harness 使用相同的 Slang gfx Vulkan 后端。对 R、RG 和 RGBA 分别以 FP32 运算写入两张 128×128 图像，一张为 32F，一张为 16F。'
                '通过传输回读原始纹素，逐像素核对 32F 与精确输入。相同数据还分别经过 f32tof16 和 packHalf2x16，再写回 R32F。</p>'+
                table(["候选格式","像素","相对 32F 有误差","最大绝对误差","RMSE","不同于显式 pack","与向零舍入比对"],image_rows,labelledby="vulkan-textures-heading")+
                '<p>输入为 (i − 8192) / 8192，i = 0…16383。每个像素的各通道同值，计数按像素。两条显式编解码的 GPU 输出逐点相同，'
                '并与 CPU 最近偶数 binary16 参考一致。格式写入的舍入结论适用于本机与本次正常数及零的网格。</p>')
    segments=[]
    for c in ca:
        for r in results[c.key]["bands"]:
            interval=f'[{r["lo"]:g}, {r["hi"]:g}'+("]" if r["closed"] else ")")
            segments.append([c.title,link(out/"cases"/r["file"],interval),f'{r["n"]:,}',f'{r["loss"]:,}',num(r["maximum"][1]),str(r["nonfinite"])])
    scope=(f'扫描当前工作树中 Shaders 的 {inventory["scanned"]["Shaders"]} 个 shader/头文件、'
           f'Asset/Materials 的 {inventory["scanned"]["Asset/Materials"]} 个材质 shader，另查 tests 中的 {inventory["scanned"]["tests"]} 个 shader。'
           '覆盖原生 half、显式打包解包、精度别名、已识别的存储前抖动及 Slang 类型化图像。保留 Interop 和随项目交付的 ThirdParty，排除 External SDK、生成目录与注释。'
           '定义、调用者和宿主格式分开计数。预处理条件、实际启用的 pass 和分支决定每帧执行路径。')
    body=(section("测量发现",conclusions)+section("Vulkan 纹理写入与回读",image_text,heading_id="vulkan-textures-heading")+
          section("数值用例",'<p>基线使用 FP32，候选取项目已有的相关路径。比较同一输入到逐点 FP64 参考的绝对误差。两侧均有限的样本用于误差指标，候选非有限结果单列。'
                  'HZB 的“回归数”包含设计预期的保守偏置。各用例的单位、输入分布和语义不同。</p>'+table(["用例与报告","样本","回归数","基线 RMSE","候选 RMSE","候选最大误差","非有限"],card,labelledby="numeric-cases-heading"),heading_id="numeric-cases-heading")+
          section("重点输入区间",table(["用例","输入区间","样本","回归数","最大有限误差","非有限"],segments,labelledby="key-intervals-heading"),heading_id="key-intervals-heading")+
          section("源码清单",'<p>'+scope+'</p>'+inventory_html)+section("调用路径与 CPU 绑定",callers+
              f'<details><summary>展开 {len(host)} 个宿主文件中的格式声明、读写约束和映射</summary><p>这些是候选绑定证据，包含枚举映射、读取端和备选格式。上表列出已核对的调用关系。</p>{hosts}</details>',heading_id="callers-heading")+
          section("输入、参考值与复测",'<p>来自构造的标量、向量分量、邻域或阈值切片。覆盖输入域由各用例列出。次数和百分比只描述测试集，最终图像误差及耗时需在渲染场景中测量。</p>'+
              ''.join(methods)+'<p>'+link(out/"inventory.json","源码索引 JSON")+' · '+link(out/"results.json","指标 JSON")+' · '+
              link(out/"image-results.json","纹理回读指标")+' · '+link(ROOT/"shader-math-harness/examples/metallic_fp16/README.md","复测说明")+'</p>'))
    (out/"report.html").write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Metallic · 项目 FP16 精度量化</title><style>
*{box-sizing:border-box}body{margin:0;background:#eff4f3;color:#172f31;font:15px/1.65 Inter,"Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:28px 18px 60px}
header,section{padding:24px 28px;border-radius:12px;background:#fff;border:1px solid #cfdbd8;margin-bottom:14px}header{background:#153c40;color:white}header p{color:#d6ebe7;margin:6px 0}.metrics{font-size:18px}h1{font-size:clamp(27px,5vw,45px);margin:0 0 12px}h2{font-size:22px;margin:0 0 14px}h3{margin:22px 0 8px;font-size:16px}
a{color:#006554;text-underline-offset:3px}p{margin:8px 0}b{color:#0b5851}.scroll{overflow:auto}.scroll:focus-visible,pre:focus-visible{outline:2px solid #006554;outline-offset:2px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;text-align:left;border-bottom:1px solid #dae3e1;vertical-align:top}th{color:#415e60;background:#f0f5f4;font-weight:600;white-space:nowrap}td{min-width:38px}td a{overflow-wrap:anywhere}summary{cursor:pointer;color:#0d5652}details{margin:6px 0}details ul{padding-left:20px}code{font:13px/1.5 "IBM Plex Mono",Consolas,monospace;overflow-wrap:anywhere}@media(max-width:650px){main{padding:12px 8px}header,section{padding:16px 12px}td{min-width:66px}}@media print{main{max-width:none;padding:0}.scroll{overflow:visible}body{background:white}th,td{font-size:10px}}
</style><main><header><h1>Metallic · FP16 精度量化</h1>'''+intro+'</header>'+body+'</main></html>',encoding="utf-8")
