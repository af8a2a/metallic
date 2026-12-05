"""Run the project FP16 suite from the repository root. Requires the standalone harness."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import struct
import sys
from html.parser import HTMLParser

sys.dont_write_bytecode = True
from cases import cases, f32
from inventory import ROOT, collect


class Tables(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = ""

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def pair(self, label):
        return [None if v == "—" else float(v) for v in next(row[1:3] for row in self.rows if row[0] == label)]


def measure(cli, shader, xs, oracle, prefix):
    csv, html = prefix.with_suffix(".csv"), prefix.with_suffix(".html")
    with csv.open("w", encoding="utf-8", newline="\n") as f:
        f.write("input,reference\n")
        for x in xs:
            f.write(f"{x:.17g},{oracle(x):.17g}\n")
    p = subprocess.run([cli, "run", shader, csv, "--output", html, "--check"], capture_output=True,
                       encoding="utf-8", errors="replace", cwd=ROOT, timeout=90)
    if p.returncode not in (0, 2):
        raise RuntimeError(f"{prefix.name}: {p.stdout}{p.stderr}")
    match = re.search(r"(\d+) samples: improved=(\d+) regressed=(\d+) equal=(\d+) both_nonfinite=(\d+)",p.stdout)
    n, gain, loss, tie, invalid = map(int, match.groups())
    table = Tables(html.read_text(encoding="utf-8"))
    nonfinite = table.pair("非有限输出数")
    assert n == len(xs) == gain+loss+tie+invalid and nonfinite[0] == 0
    assert p.returncode == (2 if loss or nonfinite[1] else 0)
    return dict(n=n,gain=gain,loss=loss,tie=tie,nonfinite=int(nonfinite[1]),
                rmse=table.pair("均方根误差 · RMSE"),p95=table.pair("P95 绝对误差"),
                maximum=table.pair("最大绝对误差"),examples=[r for r in table.rows if len(r)==6 and r[0].isdigit()],
                device=p.stdout.splitlines()[0],file=html.name)


def run_suite(cli, out):
    details = out / "cases"
    details.mkdir(parents=True, exist_ok=True)
    results = {}
    for c in cases():
        shader = details / (c.key + ".slang")
        shader.write_text(c.shader, encoding="utf-8")
        xs = sorted(set(map(f32,c.inputs)))
        run = measure(cli,shader,xs,c.oracle,details/c.key)
        if c.check:
            control = measure(cli,shader,xs,c.check,details/(c.key+"-control"))
            assert control["maximum"][1] == control["nonfinite"] == 0, (c.key,control)
            run["control"] = control["file"]
        # Isolate domains that collapse into one exponent band of the standard report.
        ranges = {"ao-variance":[0,.25,.5,.75,1], "reflection":[0,164,328,655.04,701],
                  "fog-hdr":[0,32768,65504,65520,100001], "motion":[998,999.5,1000,1000.5,1002]}
        run["bands"] = []
        boundaries = ranges.get(c.key, [])
        for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
            last = i == len(boundaries)-2
            subset = [x for x in xs if a <= x < b or (last and x==b)]
            part = measure(cli,shader,subset,c.oracle,details/(c.key+f"-band{i}"))
            run["bands"].append(dict(lo=a,hi=b,closed=last,**part))
        if run["bands"]:
            for k in ("n","gain","loss","tie","nonfinite"):
                assert sum(b[k] for b in run["bands"]) == run[k]
        print(c.key,run["n"],run["loss"],run["nonfinite"],run["maximum"],flush=True)
        results[c.key] = run
    devices = {v["device"] for v in results.values()}
    assert len(devices)==1
    return results


def measure_images(exe, out):
    out.mkdir(parents=True,exist_ok=True)
    gpu = subprocess.run([exe,out],check=True,capture_output=True,text=True,timeout=90).stdout.strip()
    def load(name, fmt, channels):
        rows=list(struct.iter_unpack("<"+fmt*channels,(out/(name+".bin")).read_bytes()))
        assert len(rows)==16384 and all(len(set(r))==1 for r in rows)
        return [r[0] for r in rows]
    encoded=load("r32f-half","f",1)
    assert load("r32f-pack","f",1)==encoded
    result={}
    for name,channels in [("r",1),("rg",2),("rgba",4)]:
        base=load(name+"32f","f",channels)
        cand=load(name+"16f","e",channels)
        assert all(x==(i-8192)/8192 for i,x in enumerate(base))
        errors=[abs(x-y) for x,y in zip(base,cand)]
        assert all(math.isfinite(e) for e in errors)
        different=[i for i in range(len(base)) if cand[i]!=encoded[i]]
        nearest=[struct.unpack("<e",struct.pack("<e",x))[0] for x in base]
        assert nearest==encoded
        towards_zero=[]
        for x,y in zip(base,nearest):
            bits=int.from_bytes(struct.pack("<e",y),"little")-(abs(y)>abs(x))
            towards_zero.append(struct.unpack("<e",bits.to_bytes(2,"little"))[0])
        result[name+"16f"]=dict(n=len(base),loss=sum(e>0 for e in errors),maximum=max(errors),
            rmse=math.sqrt(sum(e*e for e in errors)/len(base)),different=len(different),
            matches_toward_zero=cand==towards_zero,
            example=([base[different[0]],encoded[different[0]],cand[different[0]]] if different else []))
    return dict(adapter=gpu,formats=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli",type=Path,default=ROOT/"build-shader-math-harness/MetallicShaderMathHarness.exe")
    parser.add_argument("--out",type=Path,default=ROOT/"shader-math-harness-output/project-fp16")
    parser.add_argument("--image-probe",type=Path,default=ROOT/"build-shader-math-harness/MetallicFP16ImageProbe.exe")
    args=parser.parse_args()
    out=args.out.resolve()
    results=run_suite(args.cli.resolve(),out)
    images=measure_images(args.image_probe.resolve(),out/"images")
    assert images["adapter"] == next(iter(results.values()))["device"].split(" | ")[0]
    inventory=collect()
    (out/"inventory.json").write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"image-results.json").write_text(json.dumps(images,indent=2),encoding="utf-8")
    from report import render
    render(out,inventory,results,images)


if __name__ == "__main__":
    main()
