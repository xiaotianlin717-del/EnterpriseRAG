"""EnterpriseRAG Task 8.3: repeated isolated GPU benchmark with resource sampling.

Run from repository root with .venv-openvino/Scripts/python.exe.
Each trial starts a new Python process and preserves the existing benchmark's output.
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
BASE_SCRIPT = ROOT / 'backend/evaluation/gpu_concurrency_128.py'
BASE_RESULT = ROOT / 'backend/evaluation/performance_results/gpu_concurrency_128.json'
OUTPUT_ROOT = ROOT / 'backend/evaluation/performance_results'
BATCHES = (8, 16)


def gpu_counter_snapshot():
    """Windows performance counters. GPU values are aggregate across all processes."""
    if sys.platform != 'win32':
        return {}
    script = r'''
$ErrorActionPreference='Stop'
$paths=@('\GPU Engine(*)\Utilization Percentage','\GPU Adapter Memory(*)\Shared Usage','\GPU Adapter Memory(*)\Dedicated Usage')
$rows=(Get-Counter -Counter $paths -MaxSamples 1 -ErrorAction Stop).CounterSamples |
  Select-Object Path,CookedValue
$rows | ConvertTo-Json -Compress
'''
    try:
        result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                                capture_output=True, text=True, timeout=12, check=True)
        rows = json.loads(result.stdout.strip())
        if isinstance(rows, dict):
            rows = [rows]
        engines = [float(x['CookedValue']) for x in rows if 'gpu engine(' in x['Path'].lower()
                   and 'engtype_' in x['Path'].lower()]
        shared = [float(x['CookedValue']) for x in rows if 'gpu adapter memory(' in x['Path'].lower()
                  and 'shared usage' in x['Path'].lower()]
        dedicated = [float(x['CookedValue']) for x in rows if 'gpu adapter memory(' in x['Path'].lower()
                     and 'dedicated usage' in x['Path'].lower()]
        # Maximum individual engine represents a useful activity proxy, not device-wide utilization.
        return {'gpu_engine_max_pct': max(engines, default=None),
                'gpu_shared_total_mib': sum(shared)/1048576 if shared else None,
                'gpu_dedicated_total_mib': sum(dedicated)/1048576 if dedicated else None}
    except (OSError, ValueError, subprocess.SubprocessError, KeyError, TypeError):
        return {}


def observe(process, out, stop, interval):
    proc = psutil.Process(process.pid)
    try:
        proc.cpu_percent(None)
    except psutil.Error:
        return
    while not stop.is_set():
        sample = {'time_utc': datetime.now(timezone.utc).isoformat(),
                  'system_cpu_pct': psutil.cpu_percent(interval=None),
                  'system_memory_used_mib': psutil.virtual_memory().used/1048576}
        try:
            sample['process_rss_mib'] = proc.memory_info().rss/1048576
            sample['process_cpu_pct'] = proc.cpu_percent(None)
        except psutil.Error:
            pass
        sample.update(gpu_counter_snapshot())
        out.append(sample)
        stop.wait(interval)


def summarize_samples(samples):
    summary = {'sample_count': len(samples)}
    for key in ('system_cpu_pct','system_memory_used_mib','process_rss_mib','process_cpu_pct',
                'gpu_engine_max_pct','gpu_shared_total_mib','gpu_dedicated_total_mib'):
        vals = [s[key] for s in samples if isinstance(s.get(key), (int,float))]
        summary[key + '_peak'] = round(max(vals),3) if vals else None
        summary[key + '_mean'] = round(statistics.mean(vals),3) if vals else None
    return summary


def run_trial(batch, round_number, directory, interval):
    label = f'batch_{batch}_round_{round_number}'
    env = os.environ.copy()
    env.update({'HF_HUB_OFFLINE':'1', 'BGE_M3_BACKEND':'openvino',
                'BGE_M3_OV_DEVICE':'GPU',
                'BGE_M3_OV_MODEL_PATH':'models/openvino/bge-m3-dense-fp32/openvino_model.xml',
                'BGE_RERANKER_BACKEND':'openvino','BGE_RERANKER_OV_DEVICE':'GPU',
                'BGE_RERANKER_OV_PRECISION':'f32','BGE_RERANKER_BATCH_SIZE':str(batch),
                'BGE_RERANKER_MAX_LENGTH':'128',
                'BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS':'1'})
    print('RUN',label,flush=True)
    start = time.perf_counter()
    with (directory / f'{label}.log').open('w',encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, '-m','backend.evaluation.gpu_concurrency_128'],
                                   cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        samples=[]
        stop=threading.Event()
        monitor=threading.Thread(target=observe,args=(process,samples,stop,interval),daemon=True)
        monitor.start()
        exit_code=process.wait()
        stop.set()
        monitor.join(timeout=15)
    duration = time.perf_counter()-start
    (directory / f'{label}_resources.json').write_text(json.dumps(samples,indent=2),encoding='utf-8')
    info={'batch_size':batch,'round':round_number,'return_code':exit_code,
          'duration_s':round(duration,3),'resources':summarize_samples(samples)}
    if exit_code != 0 or not BASE_RESULT.exists():
        info['error']='benchmark subprocess failed or output missing; inspect log'
        return info
    target=directory/f'{label}.json'
    shutil.copy2(BASE_RESULT,target)
    report=json.loads(target.read_text(encoding='utf-8'))
    info['mode']=report.get('mode')
    info['repeat_per_concurrency']=report.get('repeat')
    info['rows']=[dict(row, batch_size=batch,round=round_number) for row in report['results']]
    return info


def make_summary(trials):
    rows=[r for t in trials for r in t.get('rows',[]) if r['strategy']=='hybrid_reranker']
    summary=[]
    for batch in BATCHES:
        for concurrency in (1,5,10,20):
            selected=[r for r in rows if r['batch_size']==batch and r['concurrency']==concurrency]
            entry={'batch_size':batch,'concurrency':concurrency,'rounds':len(selected),
                   'requests':sum(r['requests'] for r in selected),
                   'failed':sum(r['failed'] for r in selected)}
            for field in ('mean_ms','p50_ms','p95_ms','p99_ms','throughput_rps'):
                values=[r[field] for r in selected]
                entry[field+'_mean']=round(statistics.mean(values),3) if values else None
                entry[field+'_stdev']=round(statistics.stdev(values),3) if len(values)>1 else None
            summary.append(entry)
    return rows,summary


def save_results(directory,trials):
    rows,summary=make_summary(trials)
    (directory/'raw_results.json').write_text(json.dumps(trials,ensure_ascii=False,indent=2),encoding='utf-8')
    (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if rows:
        with (directory/'detailed_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=sorted({k for row in rows for k in row}),extrasaction='ignore')
            writer.writeheader(); writer.writerows(rows)
    text=['# Task 8.3 Stability Benchmark','',
          f'Generated: {datetime.now(timezone.utc).isoformat()}','',
          'Intel iGPU: Windows GPU counters are adapter-wide and include other desktop applications.',
          'GPU memory represents shared/dedicated adapter counters; values are not model-only usage.',
          'Each row P95/P99 is based on the source benchmark request sample size.',
          'Round means are descriptive; they are not pooled per-request percentiles.','',
          '| Batch | Concurrency | Rounds | Failed | P95 mean ms | P95 SD | RPS mean | RPS SD |',
          '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        fmt=lambda k: 'N/A' if r[k] is None else str(r[k])
        text.append(f"| {r['batch_size']} | {r['concurrency']} | {r['rounds']} | {r['failed']} | {fmt('p95_ms_mean')} | {fmt('p95_ms_stdev')} | {fmt('throughput_rps_mean')} | {fmt('throughput_rps_stdev')} |")
    text.extend(['','## Resource peaks by trial','',
                 '| Batch | Round | System CPU % | Process RSS MiB | GPU engine max % | GPU shared MiB |',
                 '|---:|---:|---:|---:|---:|---:|'])
    for t in trials:
        m=t['resources']; fmt=lambda k: 'N/A' if m.get(k) is None else str(m[k])
        text.append(f"| {t['batch_size']} | {t['round']} | {fmt('system_cpu_pct_peak')} | {fmt('process_rss_mib_peak')} | {fmt('gpu_engine_max_pct_peak')} | {fmt('gpu_shared_total_mib_peak')} |")
    (directory/'stability_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--interval',type=float,default=2.0)
    args=parser.parse_args()
    if args.rounds<1 or args.interval<=0:
        parser.error('rounds and interval must be positive')
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(BASE_SCRIPT)
    directory=OUTPUT_ROOT/f'task8_3_stability_{datetime.now():%Y%m%d_%H%M%S}'
    directory.mkdir(parents=True,exist_ok=False)
    trials=[]
    for round_number in range(1,args.rounds+1):
        # Alternate batch order between rounds to mitigate drift.
        order=BATCHES if round_number%2 else tuple(reversed(BATCHES))
        for batch in order:
            trial=run_trial(batch,round_number,directory,args.interval)
            trials.append(trial)
            save_results(directory,trials)
            if trial.get('error'):
                raise RuntimeError(f"{batch=} {round_number=}: {trial['error']} in {directory}")
    print('COMPLETE:',directory,flush=True)


if __name__=='__main__':
    main()
