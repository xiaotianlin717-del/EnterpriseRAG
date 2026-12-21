"""EnterpriseRAG Task 8.3 calibrated stability benchmark.

Run from the repository root with .venv-openvino/Scripts/python.exe.
Each trial launches the existing gpu_concurrency_128 benchmark in an isolated
process. Windows GPU counters are filtered by the OpenVINO GPU LUID and target
process PID. Process memory includes the benchmark process tree.
"""
from __future__ import annotations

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
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[2]
BASE_SCRIPT = ROOT / "backend/evaluation/gpu_concurrency_128.py"
BASE_RESULT = ROOT / "backend/evaluation/performance_results/gpu_concurrency_128.json"
OUTPUT_ROOT = ROOT / "backend/evaluation/performance_results"
BATCHES = (8, 16)
CONCURRENCIES = (1, 5, 10, 20)


def get_gpu_identity() -> dict[str, Any]:
    """Resolve the Windows LUID from OpenVINO bytes or a hex string."""
    identity: dict[str, Any] = {
        "device_name": None, "device_luid": None,
        "windows_luid_filter": None, "total_memory_bytes": None,
    }
    try:
        import openvino as ov
        core = ov.Core()
        identity["device_name"] = core.get_property("GPU", "FULL_DEVICE_NAME")
        raw_luid = core.get_property("GPU", "DEVICE_LUID")
        if isinstance(raw_luid, (bytes, bytearray, memoryview)):
            luid_bytes = bytes(raw_luid)
            luid_text = luid_bytes.hex()
        else:
            luid_text = str(raw_luid).strip().lower()
            normalized = (luid_text.removeprefix("0x").replace(" ", "")
                          .replace("-", "").replace(":", ""))
            try:
                luid_bytes = bytes.fromhex(normalized) if len(normalized) == 16 else b""
            except ValueError:
                luid_bytes = b""
        identity["device_luid"] = luid_text
        if len(luid_bytes) == 8:
            low = int.from_bytes(luid_bytes[:4], "little", signed=False)
            high = int.from_bytes(luid_bytes[4:], "little", signed=False)
            identity["windows_luid_filter"] = f"luid_0x{high:08x}_0x{low:08x}"
        else:
            identity["luid_parse_error"] = f"Unexpected LUID format: {luid_text}"
        identity["total_memory_bytes"] = int(core.get_property("GPU", "GPU_DEVICE_TOTAL_MEM_SIZE"))
    except Exception as exc:
        identity["identity_error"] = f"{type(exc).__name__}: {exc}"
    return identity

def gpu_counter_snapshot(target_pids: list[int], luid_filter: str | None) -> dict[str, Any]:
    """Read GPU counters for the target Intel adapter and process tree PIDs.

    ``target_pids`` must be an iterable of process IDs. Passing a bare ``int``
    is rejected explicitly instead of failing later with the opaque
    ``TypeError: 'int' object is not iterable``.
    """
    if isinstance(target_pids, (int, bool)):
        raise TypeError(
            "target_pids must be an iterable of integers, not a single int; "
            "wrap the pid in a list, e.g. gpu_counter_snapshot([pid], luid)"
        )
    if isinstance(target_pids, (str, bytes, bytearray)):
        raise TypeError(
            "target_pids must be an iterable of integers, not a string/bytes; "
            "pass a list such as [pid]"
        )
    try:
        pid_list = [int(pid) for pid in target_pids]
    except TypeError as exc:
        raise TypeError("target_pids must be an iterable of integers") from exc

    if sys.platform != "win32":
        return {"gpu_counter_status": "unsupported_platform"}
    if not luid_filter:
        return {"gpu_counter_status": "missing_openvino_luid"}

    # Values are passed as literals generated from trusted runtime identifiers.
    target_luid = luid_filter.lower()
    pid_csv = ",".join(str(pid) for pid in sorted(set(pid_list)))
    script = rf'''
$ErrorActionPreference = 'Continue'
$targetLuid = '{target_luid}'
$targetPids = @('{pid_csv}'.Split(',') | Where-Object {{ $_ -match '^\d+$' }})
$paths = @(
  '\GPU Engine(*)\Utilization Percentage',
  '\GPU Adapter Memory(*)\Shared Usage',
  '\GPU Adapter Memory(*)\Dedicated Usage',
  '\GPU Process Memory(*)\Shared Usage',
  '\GPU Process Memory(*)\Dedicated Usage',
  '\GPU Process Memory(*)\Local Usage',
  '\GPU Process Memory(*)\Non Local Usage'
)
$rows = @()
$queryError = $null
try {{
  $rows = @((Get-Counter -Counter $paths -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples | ForEach-Object {{
    [pscustomobject]@{{ Path = $_.Path; CookedValue = [double]$_.CookedValue }}
  }})
}} catch {{
  $queryError = $_.Exception.Message
}}
$adapterRows = @($rows | Where-Object {{ $_.Path.ToLowerInvariant().Contains($targetLuid) }})
if ($adapterRows.Count -eq 0) {{
  $detail = if ($queryError) {{ $queryError }} else {{ 'no adapter counters matched OpenVINO LUID' }}
  Write-Error ("GPU adapter counter query failed: " + $detail)
  exit 1
}}
$processRows = @($adapterRows | Where-Object {{
  $path = $_.Path.ToLowerInvariant()
  $match = [regex]::Match($path, 'pid_(\d+)_luid_')
  $match.Success -and ($targetPids -contains $match.Groups[1].Value)
}})
$engineAdapter = @($adapterRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu engine(') }})
$engineProcess = @($processRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu engine(') }})
$adapterShared = @($adapterRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu adapter memory(') -and $_.Path.ToLowerInvariant().EndsWith('shared usage') }})
$adapterDedicated = @($adapterRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu adapter memory(') -and $_.Path.ToLowerInvariant().EndsWith('dedicated usage') }})
function MaxOrNull($items) {{ if ($items.Count -gt 0) {{ return [double](($items | Measure-Object CookedValue -Maximum).Maximum) }} return $null }}
function SumMiBOrNull($items) {{ if ($items.Count -gt 0) {{ return [double](($items | Measure-Object CookedValue -Sum).Sum / 1MB) }} return $null }}
function MaxMiBOrNull($items) {{ if ($items.Count -gt 0) {{ return [double](($items | Measure-Object CookedValue -Maximum).Maximum / 1MB) }} return $null }}
$procShared = @($processRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu process memory(') -and $_.Path.ToLowerInvariant().EndsWith('shared usage') }})
$procDedicated = @($processRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu process memory(') -and $_.Path.ToLowerInvariant().EndsWith('dedicated usage') }})
$procLocal = @($processRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu process memory(') -and $_.Path.ToLowerInvariant().EndsWith('local usage') }})
$procNonLocal = @($processRows | Where-Object {{ $_.Path.ToLowerInvariant().Contains('gpu process memory(') -and $_.Path.ToLowerInvariant().EndsWith('non local usage') }})
[pscustomobject]@{{
  adapter_counter_count = $adapterRows.Count
  process_counter_count = $processRows.Count
  target_pids = $targetPids
  query_error = $queryError
  gpu_engine_adapter_max_pct = MaxOrNull $engineAdapter
  gpu_engine_process_max_pct = MaxOrNull $engineProcess
  gpu_adapter_shared_mib = MaxMiBOrNull $adapterShared
  gpu_adapter_dedicated_mib = MaxMiBOrNull $adapterDedicated
  gpu_process_shared_mib = SumMiBOrNull $procShared
  gpu_process_dedicated_mib = SumMiBOrNull $procDedicated
  gpu_process_local_mib = SumMiBOrNull $procLocal
  gpu_process_non_local_mib = SumMiBOrNull $procNonLocal
  gpu_engine_adapter_over_100_count = @($engineAdapter | Where-Object {{ $_.CookedValue -gt 100 }}).Count
}} | ConvertTo-Json -Compress -Depth 4
'''
    started = time.perf_counter()
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=20, check=True,
        )
        payload = json.loads(result.stdout.strip())
        if not isinstance(payload, dict):
            return {"gpu_counter_status": "unexpected_payload"}
        payload["gpu_counter_status"] = "ok"
        payload["gpu_counter_query_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return payload
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"gpu_counter_status": "error",
                "gpu_counter_error": f"{type(exc).__name__}: {exc}",
                "gpu_counter_query_ms": round((time.perf_counter() - started) * 1000, 2)}


def process_tree_snapshot(root_pid: int) -> dict[str, Any]:
    """Measure root process and descendants to include worker subprocesses."""
    try:
        root = psutil.Process(root_pid)
        members = [root] + root.children(recursive=True)
    except psutil.Error:
        return {"process_root_alive": False, "process_tree_count": 0}

    rss_total = 0
    live_count = 0
    child_rss = 0
    root_rss = None
    names: list[str] = []
    live_pids: list[int] = []
    cpu_time_total = 0.0
    for proc in members:
        try:
            rss = proc.memory_info().rss
            times = proc.cpu_times()
            cpu_time_total += times.user + times.system
            rss_total += rss
            live_count += 1
            live_pids.append(proc.pid)
            names.append(proc.name())
            if proc.pid == root_pid:
                root_rss = rss
            else:
                child_rss += rss
        except psutil.Error:
            continue
    return {
        "process_root_alive": root_rss is not None,
        "process_root_rss_mib": root_rss / 1048576 if root_rss is not None else None,
        "process_children_rss_mib": child_rss / 1048576,
        "process_tree_rss_mib": rss_total / 1048576,
        "process_tree_cpu_seconds_total": cpu_time_total,
        "process_pids": live_pids,
        "process_tree_count": live_count,
        "process_names": sorted(set(names)),
    }


def observe(process: subprocess.Popen, out: list[dict[str, Any]], stop: threading.Event,
            interval: float, gpu_identity: dict[str, Any]) -> None:
    try:
        root = psutil.Process(process.pid)
        root.cpu_percent(None)
        for child in root.children(recursive=True):
            child.cpu_percent(None)
    except psutil.Error:
        pass

    previous_cpu_seconds = None
    previous_sample_time = None
    while not stop.is_set():
        sample_started = time.perf_counter()
        sample: dict[str, Any] = {
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "system_cpu_pct": psutil.cpu_percent(interval=None),
            "system_memory_used_mib": psutil.virtual_memory().used / 1048576,
            "benchmark_pid": process.pid,
        }
        sample.update(process_tree_snapshot(process.pid))
        cpu_seconds = sample.get("process_tree_cpu_seconds_total")
        if isinstance(cpu_seconds, (int, float)) and previous_sample_time is not None:
            elapsed = sample_started - previous_sample_time
            sample["process_tree_cpu_pct"] = (
                max(0.0, (cpu_seconds - previous_cpu_seconds) / elapsed * 100.0)
                if elapsed > 0 else None
            )
        else:
            sample["process_tree_cpu_pct"] = None
        if isinstance(cpu_seconds, (int, float)):
            previous_cpu_seconds = cpu_seconds
            previous_sample_time = sample_started
        sample.update(gpu_counter_snapshot(sample.get("process_pids", []), gpu_identity.get("windows_luid_filter")))
        sample["sample_collection_ms"] = round((time.perf_counter() - sample_started) * 1000, 2)
        out.append(sample)
        stop.wait(interval)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"sample_count": len(samples)}
    keys = (
        "system_cpu_pct", "system_memory_used_mib", "process_root_rss_mib",
        "process_children_rss_mib", "process_tree_rss_mib", "process_tree_cpu_pct",
        "gpu_engine_adapter_max_pct", "gpu_engine_process_max_pct",
        "gpu_adapter_shared_mib", "gpu_adapter_dedicated_mib",
        "gpu_process_shared_mib", "gpu_process_dedicated_mib",
        "gpu_process_local_mib", "gpu_process_non_local_mib", "gpu_counter_query_ms",
        "sample_collection_ms",
    )
    for key in keys:
        values = [s[key] for s in samples if isinstance(s.get(key), (int, float))]
        summary[key + "_peak"] = round(max(values), 3) if values else None
        summary[key + "_mean"] = round(statistics.mean(values), 3) if values else None
    summary["gpu_counter_statuses"] = sorted({str(s.get("gpu_counter_status")) for s in samples})
    summary["gpu_counter_success_count"] = sum(s.get("gpu_counter_status") == "ok" for s in samples)
    summary["gpu_counter_error_count"] = sum(s.get("gpu_counter_status") == "error" for s in samples)
    summary["gpu_counter_success_rate"] = round(
        summary["gpu_counter_success_count"] / len(samples), 4) if samples else None
    summary["gpu_counter_errors"] = sorted({
        str(s["gpu_counter_error"])[:300]
        for s in samples if s.get("gpu_counter_error")
    })
    summary["gpu_adapter_counter_count_max"] = max(
        (int(s.get("adapter_counter_count", 0)) for s in samples), default=0)
    summary["gpu_process_counter_count_max"] = max(
        (int(s.get("process_counter_count", 0)) for s in samples), default=0)
    return summary


def run_trial(batch: int, round_number: int, directory: Path, interval: float,
              gpu_identity: dict[str, Any]) -> dict[str, Any]:
    label = f"batch_{batch}_round_{round_number}"
    env = os.environ.copy()
    env.update({
        "HF_HUB_OFFLINE": "1",
        "BGE_M3_BACKEND": "openvino",
        "BGE_M3_OV_DEVICE": "GPU",
        "BGE_M3_OV_MODEL_PATH": "models/openvino/bge-m3-dense-fp32/openvino_model.xml",
        "BGE_RERANKER_BACKEND": "openvino",
        "BGE_RERANKER_OV_DEVICE": "GPU",
        "BGE_RERANKER_OV_PRECISION": "f32",
        "BGE_RERANKER_BATCH_SIZE": str(batch),
        "BGE_RERANKER_MAX_LENGTH": "128",
        "BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS": "1",
    })
    print("RUN", label, flush=True)
    start = time.perf_counter()
    with (directory / f"{label}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "backend.evaluation.gpu_concurrency_128"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        samples: list[dict[str, Any]] = []
        stop = threading.Event()
        monitor = threading.Thread(
            target=observe, args=(process, samples, stop, interval, gpu_identity), daemon=True)
        monitor.start()
        exit_code = process.wait()
        stop.set()
        monitor.join(timeout=30)
    duration = time.perf_counter() - start
    (directory / f"{label}_resources.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    info: dict[str, Any] = {
        "batch_size": batch, "round": round_number, "return_code": exit_code,
        "duration_s": round(duration, 3), "resources": summarize_samples(samples),
    }
    if exit_code != 0 or not BASE_RESULT.exists():
        info["error"] = "benchmark subprocess failed or output missing; inspect log"
        return info
    target = directory / f"{label}.json"
    shutil.copy2(BASE_RESULT, target)
    report = json.loads(target.read_text(encoding="utf-8"))
    info["mode"] = report.get("mode")
    info["repeat_per_concurrency"] = report.get("repeat")
    info["rows"] = [dict(row, batch_size=batch, round=round_number) for row in report["results"]]
    return info


def make_summary(trials: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [r for t in trials for r in t.get("rows", []) if r.get("strategy") == "hybrid_reranker"]
    summary: list[dict[str, Any]] = []
    for batch in BATCHES:
        for concurrency in CONCURRENCIES:
            selected = [r for r in rows if r["batch_size"] == batch and r["concurrency"] == concurrency]
            entry: dict[str, Any] = {
                "batch_size": batch, "concurrency": concurrency, "rounds": len(selected),
                "requests": sum(r["requests"] for r in selected),
                "failed": sum(r["failed"] for r in selected),
            }
            for field in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_rps"):
                values = [r[field] for r in selected if isinstance(r.get(field), (int, float))]
                entry[field + "_mean"] = round(statistics.mean(values), 3) if values else None
                entry[field + "_stdev"] = round(statistics.stdev(values), 3) if len(values) > 1 else None
            summary.append(entry)
    return rows, summary


def save_results(directory: Path, trials: list[dict[str, Any]], gpu_identity: dict[str, Any]) -> None:
    rows, summary = make_summary(trials)
    (directory / "raw_results.json").write_text(
        json.dumps(trials, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "gpu_identity.json").write_text(
        json.dumps(gpu_identity, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        with (directory / "detailed_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row}), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    text = [
        "# Task 8.3 Calibrated Stability Benchmark", "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}", "",
        f"GPU: {gpu_identity.get('device_name') or 'unknown'}",
        f"OpenVINO DEVICE_LUID: {gpu_identity.get('device_luid') or 'unknown'}",
        f"Windows LUID filter: {gpu_identity.get('windows_luid_filter') or 'unavailable'}",
        f"GPU reported memory capacity: {gpu_identity.get('total_memory_bytes') or 'unknown'} bytes", "",
        "GPU adapter metrics are filtered by the OpenVINO LUID. Process GPU memory is filtered by adapter LUID and all observed benchmark process-tree PIDs.",
        "Process RSS includes the benchmark process tree; root and descendants are also retained separately.",
        "GPU engine values are per-engine counter values. Values above 100 are preserved and counted for inspection.",
        "P95/P99 are calculated by the source benchmark from its request samples; cross-round means are descriptive.", "",
        "| Batch | Concurrency | Rounds | Requests | Failed | P95 mean ms | P95 SD | P99 mean ms | RPS mean | RPS SD |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        fmt = lambda k: "N/A" if r[k] is None else str(r[k])
        text.append(
            f"| {r['batch_size']} | {r['concurrency']} | {r['rounds']} | {r['requests']} | {r['failed']} | "
            f"{fmt('p95_ms_mean')} | {fmt('p95_ms_stdev')} | {fmt('p99_ms_mean')} | "
            f"{fmt('throughput_rps_mean')} | {fmt('throughput_rps_stdev')} |"
        )
    text.extend([
        "", "## Resource peaks by trial", "",
        "| Batch | Round | System CPU % | Process tree RSS MiB | GPU engine adapter max % | GPU engine process max % | GPU process shared MiB | GPU adapter shared MiB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for trial in trials:
        m = trial["resources"]
        fmt = lambda k: "N/A" if m.get(k) is None else str(m[k])
        text.append(
            f"| {trial['batch_size']} | {trial['round']} | {fmt('system_cpu_pct_peak')} | "
            f"{fmt('process_tree_rss_mib_peak')} | {fmt('gpu_engine_adapter_max_pct_peak')} | "
            f"{fmt('gpu_engine_process_max_pct_peak')} | {fmt('gpu_process_shared_mib_peak')} | "
            f"{fmt('gpu_adapter_shared_mib_peak')} |"
        )
    text.extend(["", "## GPU monitoring quality", "",
                 "| Batch | Round | Samples | GPU success rate | Process counters max | GPU counter errors |",
                 "|---:|---:|---:|---:|---:|---:|"])
    for trial in trials:
        m = trial["resources"]
        text.append(f"| {trial['batch_size']} | {trial['round']} | {m['sample_count']} | "
                    f"{m.get('gpu_counter_success_rate')} | {m.get('gpu_process_counter_count_max')} | "
                    f"{m.get('gpu_counter_error_count')} |")
    (directory / "stability_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    if args.rounds < 1 or args.interval <= 0:
        parser.error("rounds and interval must be positive")
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(BASE_SCRIPT)

    gpu_identity = get_gpu_identity()
    if sys.platform == "win32" and not gpu_identity.get("windows_luid_filter"):
        raise RuntimeError(f"Unable to resolve OpenVINO GPU LUID: {gpu_identity}")

    directory = OUTPUT_ROOT / f"task8_3_stability_v3_{datetime.now():%Y%m%d_%H%M%S}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "gpu_identity.json").write_text(
        json.dumps(gpu_identity, ensure_ascii=False, indent=2), encoding="utf-8")
    trials: list[dict[str, Any]] = []
    for round_number in range(1, args.rounds + 1):
        order = BATCHES if round_number % 2 else tuple(reversed(BATCHES))
        for batch in order:
            trial = run_trial(batch, round_number, directory, args.interval, gpu_identity)
            trials.append(trial)
            save_results(directory, trials, gpu_identity)
            if trial.get("error"):
                raise RuntimeError(f"batch={batch} round={round_number}: {trial['error']} in {directory}")
    print("COMPLETE:", directory, flush=True)


if __name__ == "__main__":
    main()
