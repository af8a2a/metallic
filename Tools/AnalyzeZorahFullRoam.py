"""Summarize Full editor replay. Nested scopes and independent submits are never summed."""
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict


def distribution(values):
    if not values:
        return None
    data = sorted(values)
    def percentile(p):
        return data[max(0, math.ceil(len(data)*p)-1)]
    return dict(count=len(data), mean=sum(data)/len(data), p50=percentile(.5),
                p95=percentile(.95), p99=percentile(.99), max=data[-1])


def frame_stats(rows):
    values = [r['frameMs'] for r in rows]
    run = longest = 0
    for v in values:
        run = run+1 if v > 1000/30 else 0
        longest = max(run, longest)
    return dict(frameMs=distribution(values), overBudget=sum(v > 1000/30 for v in values),
                longestOverBudgetRun=longest, sampledRouteMeets30Fps=bool(values) and max(values) <= 1000/30)


def diagnostic_run(capture):
    return bool(capture.get("diagnosticRun", False) or capture.get("graphicsCaptureInjected") is True or
                capture.get("shaderDebugMode") not in (None, "disabled"))


DIAGNOSTIC_NOTICE = '**Diagnostic run: capture injection, non-default shader compilation or workload replay/copies perturb timing; not a performance acceptance sample.**'


def analyze(root):
    capture = json.loads((root/'Capture.json').read_text(encoding='utf-8-sig'))
    if capture['status'] != 'capture_complete':
        raise ValueError('Capture incomplete')
    rows = [json.loads(line) for line in (root/'Frames.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    if len(rows) != capture['frames'] or not rows or len({r['frame'] for r in rows}) != len(rows):
        raise ValueError('Frame count/identity mismatch')
    if any(not math.isfinite(r['frameMs']) or r['frameMs'] <= 0 for r in rows):
        raise ValueError('Invalid frame times')
    definitions = {s['id']: s for s in capture['scopes']}
    stages = defaultdict(list)
    stage_timers = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    timers = defaultdict(lambda: defaultdict(list))
    for row in rows:
        stages[row['stage']].append(row)
        for s in row['scopes']:
            timers[s['id']]['cpu'].append(s['cpuMs'])
            stage_timers[row['stage']][s['id']]['cpu'].append(s['cpuMs'])
            if s['gpuMs'] is not None:
                timers[s['id']]['gpu'].append(s['gpuMs'])
                stage_timers[row['stage']][s['id']]['gpu'].append(s['gpuMs'])
    scopes = [dict(**definitions[i], cpuMs=distribution(v['cpu']), gpuMs=distribution(v['gpu'])) for i,v in timers.items()]
    frozen = capture.get('streamingFreeze', {}).get('enabled', False)
    # Frozen diagnostic cuts reuse RTAS; those build scopes are intentionally absent.
    required = ['Deferred shading']
    if not frozen:
        required += ['BLAS reset','BLAS cut compare','BLAS count','BLAS setup','BLAS insert','BLAS build']
        # Parallel RTAS records TLAS input/build inside one compute scope.
        if any(s['path'].endswith('/Async TLAS build') for s in scopes):
            required += ['Async TLAS build']
        else:
            required += ['TLAS input','TLAS build']
    missing = [name for name in required if not any(s['path'].endswith('/'+name) and s['gpuMs'] and s['gpuMs']['count']==len(rows) for s in scopes)]
    if missing:
        raise ValueError(f'Missing {"frozen shading" if frozen else "RTAS"} timing coverage: {missing}')
    if not any(s['path'].endswith('/Texture streaming') and s['cpuMs']['count']==len(rows) for s in scopes):
        raise ValueError('Missing texture CPU timing coverage')
    uploads = [json.loads(line) for line in (root/'Uploads.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    executions = {s['executionId'] for r in rows for s in r['scopes'] if s['executionId'] is not None}
    uploads = [s for s in uploads if s['submitFrame'] in executions]
    metadata = [s['immutableMetadata'] for row in rows for s in row['streaming']
                if s.get('pass') == 'VBuffer' and 'immutableMetadata' in s]
    metadata_audit = None
    if 'deviceImmutableMetadata' in capture.get('config', {}):
        expected_device = capture['config']['deviceImmutableMetadata']
        if len(metadata) != len(rows):
            raise ValueError('Missing immutable metadata coverage')
        if any(s['deviceRequested'] != expected_device or not s['ready'] for s in metadata):
            raise ValueError('Immutable metadata placement/readiness mismatch')
        if expected_device and any(s['submittedBytes'] != s['bytes'] or s['stagingBytes'] != 0 for s in metadata):
            raise ValueError('Immutable metadata upload incomplete')
        metadata_audit = dict(deviceRequested=expected_device, frames=len(metadata), ready=True,
            fields={key: dict(min=min(s[key] for s in metadata), max=max(s[key] for s in metadata))
                    for key in ('bytes','allocatedBytes','submittedBytes','stagingBytes','uploadBatches','groupBytes','topologyBytes')})
    latency_reset_ids = {i for i, d in definitions.items() if d['path'].endswith('/Reset / latency tracking')}
    latency_track_ids = {i for i, d in definitions.items() if d['path'].endswith('/Track merged demand')}
    latency_combined_cpu = []
    if latency_reset_ids or latency_track_ids:
        for row in rows:
            has_reset = any(s['id'] in latency_reset_ids for s in row['scopes'])
            has_track = any(s['id'] in latency_track_ids for s in row['scopes'])
            if has_reset or has_track:
                reset_ms = sum(s['cpuMs'] for s in row['scopes'] if s['id'] in latency_reset_ids)
                track_ms = sum(s['cpuMs'] for s in row['scopes'] if s['id'] in latency_track_ids)
                latency_combined_cpu.append(reset_ms + track_ms)
    demand_latency_samples = [
        s['demandLatency'] for row in rows for s in row['streaming']
        if s.get('pass') == 'VBuffer' and isinstance(s.get('demandLatency'), dict)
    ]
    if not demand_latency_samples:
        demand_latency_samples = [
            s['demandLatency'] for row in rows for s in row['streaming']
            if isinstance(s.get('demandLatency'), dict)
        ]
    demand_latency_audit = None
    if demand_latency_samples:
        first_dl, last_dl = demand_latency_samples[0], demand_latency_samples[-1]
        demand_latency_audit = dict(
            enabled=any(bool(d.get('enabled')) for d in demand_latency_samples),
            frames=len(demand_latency_samples),
            first=first_dl,
            last=last_dl,
            deltaCount=last_dl['count'] - first_dl['count'],
            deltaAbandonedDemand=last_dl['abandonedDemand'] - first_dl['abandonedDemand'],
            deltaAbandonedPrefetch=last_dl['abandonedPrefetch'] - first_dl['abandonedPrefetch'],
            pendingDemand=distribution([d['pendingDemand'] for d in demand_latency_samples]),
            pendingPrefetch=distribution([d['pendingPrefetch'] for d in demand_latency_samples]),
        )
    vbuffer_streams = [s for row in rows for s in row['streaming'] if s.get('pass') == 'VBuffer']
    if not vbuffer_streams:
        vbuffer_streams = [s for row in rows for s in row['streaming']]
    streaming_health = None
    if vbuffer_streams:
        total_seconds = sum(r['frameMs'] for r in rows) / 1000.0
        total_uploads = sum(int(s.get('uploads', 0)) for s in vbuffer_streams)
        streaming_health = dict(
            frames=len(vbuffer_streams),
            totalUploads=total_uploads,
            durationSeconds=total_seconds,
            uploadsPerSecond=(total_uploads / total_seconds) if total_seconds > 0 else 0.0,
            maxLoadFailures=max(int(s.get('loadFailures', 0)) for s in vbuffer_streams),
            maxRequestOverflows=max(int(s.get('requestOverflows', 0)) for s in vbuffer_streams),
        )
    slowest = sorted(rows, key=lambda r:r['frameMs'], reverse=True)[:20]
    result = dict(protocol=capture['protocol'], outputExtent=capture['outputExtent'], renderExtent=capture['renderExtent'],
                  validation=capture['validationRequested'], diagnosticRun=diagnostic_run(capture),
                  graphicsCaptureInjected=capture.get("graphicsCaptureInjected"),
                  shaderDebugMode=capture.get("shaderDebugMode"),
                  immutableMetadata=metadata_audit,
                  latencyTrackingCombinedCpuMs=distribution(latency_combined_cpu),
                  demandLatency=demand_latency_audit,
                  streamingHealth=streaming_health,
                  diagnosticFrames=sum(r.get("diagnostic",False) for r in rows), **frame_stats(rows),
                  stages={k:frame_stats(v) for k,v in stages.items()}, scopes=scopes,
                  stageScopes={stage:[dict(**definitions[i], cpuMs=distribution(v['cpu']), gpuMs=distribution(v['gpu']))
                                      for i,v in counts.items()] for stage,counts in stage_timers.items()},
                  uploadGpuMs=distribution([s['gpuMs'] for s in uploads if s['gpuMs'] is not None]),
                  uploadMissingGpu=sum(s['gpuMs'] is None for s in uploads),
                  slowest=[{k:r[k] for k in ('frame','seconds','stage','frameMs','availableBytes','streaming')} for r in slowest])
    group_size = capture.get("config", {}).get("softwareGroupSize", 0)
    if group_size:
        streams = [s for row in rows for s in row["streaming"]]
        if len(streams) != len(rows):
            raise ValueError("Missing experimental group streaming samples")
        identities = [s.get("softwareRaster", {}) for s in streams]
        if any(s.get("groupSize") != group_size or s.get("subgroupSize") != 32 or
               s.get("entryPoint") != f"streamClusterRasterGroup{group_size}Main" or
               s.get("snapshotFrozen") for s in identities):
            raise ValueError("Live SW group identity/freeze mismatch")
        fingerprints = {s.get("spirvFnv1a64") for s in identities}
        if len(fingerprints) != 1 or not next(iter(fingerprints)):
            raise ValueError("Live SW shader changed")
        errors = {k: max(s[k] for s in streams) for k in ("loadFailures", "requestOverflows", "blasOverflowCount")}
        if any(errors.values()):
            raise ValueError(f"Live SW group correctness failures: {errors}")
        result["softwareGroupCorrectness"] = dict(groupSize=group_size, frames=len(streams),
            spirvFnv1a64=next(iter(fingerprints)), snapshotFrozen=False, **errors,
            uploads=sum(s["uploads"] for s in streams), evictions=sum(s["evictions"] for s in streams),
            allocationFailures=sum(s["allocationFailures"] for s in streams),
            residentPagesMin=min(s["residentPages"] for s in streams),
            residentPagesMax=max(s["residentPages"] for s in streams))
    (root/'Summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    gpu = sorted((s for s in scopes if s['gpuMs']), key=lambda s:s['gpuMs']['mean'], reverse=True)
    lines = ['# Full editor roam', '', f"Output {capture['outputExtent']}; render {capture['renderExtent']}; validation={capture['validationRequested']}.",
             '', '| Stage | Frames | p50 ms | p95 ms | p99 ms | Max ms | >33.33 ms |', '|---|---:|---:|---:|---:|---:|---:|']
    for stage, data in [('all',result), *result['stages'].items()]:
        d=data['frameMs']
        lines.append(f"| {stage} | {d['count']} | {d['p50']:.3f} | {d['p95']:.3f} | {d['p99']:.3f} | {d['max']:.3f} | {data['overBudget']} |")
    if result['diagnosticRun']:
        lines += ['', DIAGNOSTIC_NOTICE]
    lines += ['', 'GPU scopes are inclusive; do not sum parents and children. Scope means use recorded occurrences. Independent uploads are separate submissions.', '', '| Scope | GPU mean ms | GPU p99 ms |', '|---|---:|---:|']
    for s in gpu[:25]:
        lines.append(f"| {s['path']} | {s['gpuMs']['mean']:.3f} | {s['gpuMs']['p99']:.3f} |")
    (root/'Summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('frameMs','overBudget','sampledRouteMeets30Fps','uploadGpuMs')},ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('capture',type=Path)
    root=parser.parse_args().capture
    if (root/'Capture.json').exists():
        analyze(root)
    else:
        runs=sorted(p for p in root.glob('run*') if p.is_dir())
        if not runs:
            raise ValueError('No captures found')
        results=[]
        conditions=None
        for run in runs:
            c=json.loads((run/'Capture.json').read_text(encoding='utf-8-sig'))
            current={k:c[k] for k in ('outputExtent','renderExtent','validationRequested','config','absoluteKeyframes','graph','hidden','vsync')}
            current.update({k:c.get(k) for k in ('graphicsCaptureInjected','shaderDebugMode')})
            current['diagnosticRun'] = diagnostic_run(c)
            if conditions is not None and current!=conditions:
                raise ValueError('Runs have different capture conditions')
            conditions=current
            summary=json.loads((run/'Summary.json').read_text(encoding='utf-8'))
            results.append(dict(run=run.name,frameMs=summary['frameMs'],overBudget=summary['overBudget'],
                                longestOverBudgetRun=summary['longestOverBudgetRun'],uploadGpuMs=summary['uploadGpuMs'],
                                latencyTrackingCombinedCpuMs=summary.get('latencyTrackingCombinedCpuMs'),
                                demandLatency=summary.get('demandLatency'),
                                streamingHealth=summary.get('streamingHealth'),
                                diagnosticRun=current['diagnosticRun'],
                                sampledRouteMeets30Fps=summary['sampledRouteMeets30Fps']))
        aggregate=dict(conditions=conditions,runs=results,diagnosticRun=conditions['diagnosticRun'],
                       allSampledRoutesMeet30Fps=all(r['sampledRouteMeets30Fps'] for r in results))
        (root/'Comparison.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['# Full replay repetitions','',f"Output {conditions['outputExtent']}; render {conditions['renderExtent']}; hidden={conditions['hidden']}.",
               '', '| Run | Frames | p50 ms | p95 ms | p99 ms | Max ms | >33.33 ms |', '|---|---:|---:|---:|---:|---:|---:|']
        for r in results:
            d=r['frameMs']
            lines.append(f"| {r['run']} | {d['count']} | {d['p50']:.3f} | {d['p95']:.3f} | {d['p99']:.3f} | {d['max']:.3f} | {r['overBudget']} |")
        if aggregate['diagnosticRun']:
            lines += ['', DIAGNOSTIC_NOTICE]
        (root/'Comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(json.dumps(results,ensure_ascii=False))
