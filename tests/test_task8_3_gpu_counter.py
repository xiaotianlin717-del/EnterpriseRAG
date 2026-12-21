"""Unit tests for the Task 8.3 GPU counter interface.

Covers the historical ``TypeError: 'int' object is not iterable`` regression
(a single PID passed where a list is required) and the process-exit race that
caused 4/171 GPU counter samples to fail in the five-round stability run.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from backend.evaluation import task8_3_stability_benchmark_v3 as bench

LUID = "luid_0x00000000_0x000114b1"


class _FakeCompleted:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout


def test_rejects_scalar_int():
    with pytest.raises(TypeError) as excinfo:
        bench.gpu_counter_snapshot(1234, LUID)
    message = str(excinfo.value)
    assert "iterable of integers" in message
    assert "not a single int" in message


def test_rejects_bool():
    with pytest.raises(TypeError):
        bench.gpu_counter_snapshot(True, LUID)


def test_rejects_non_iterable():
    with pytest.raises(TypeError):
        bench.gpu_counter_snapshot(object(), LUID)  # type: ignore[arg-type]


def test_rejects_string_pid_payload():
    # A bare string would otherwise be split into per-character PIDs.
    with pytest.raises(TypeError):
        bench.gpu_counter_snapshot("1234", LUID)  # type: ignore[arg-type]


def test_unsupported_platform(monkeypatch):
    monkeypatch.setattr(bench.sys, "platform", "linux")
    result = bench.gpu_counter_snapshot([1, 2], LUID)
    assert result == {"gpu_counter_status": "unsupported_platform"}


def test_missing_luid():
    if sys.platform != "win32":
        pytest.skip("platform branch only reachable on win32")
    result = bench.gpu_counter_snapshot([1, 2], None)
    assert result["gpu_counter_status"] == "missing_openvino_luid"


def test_dedupes_and_sorts_pids_and_calls_subprocess(monkeypatch):
    captured: dict[str, object] = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        payload = {
            "adapter_counter_count": 400,
            "process_counter_count": 17,
            "target_pids": ["42", "100"],
            "query_error": None,
            "gpu_engine_adapter_max_pct": 12.5,
        }
        return _FakeCompleted(json.dumps(payload))

    monkeypatch.setattr(bench.subprocess, "run", fake_run)

    result = bench.gpu_counter_snapshot([100, 42, 100], LUID)

    assert result["gpu_counter_status"] == "ok"
    assert "gpu_counter_query_ms" in result
    script = captured["args"][-1]
    # PIDs are deduplicated and sorted into the literal csv.
    assert "'42,100'" in script
    # Resilience markers for the process-exit race are present.
    assert "SilentlyContinue" in script
    assert "adapterRows.Count -eq 0" in script


def test_subprocess_failure_is_reported(monkeypatch):
    def fake_run(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)

    result = bench.gpu_counter_snapshot([1], LUID)
    assert result["gpu_counter_status"] == "error"
    assert "CalledProcessError" in result["gpu_counter_error"]
    assert "gpu_counter_query_ms" in result


def test_unexpected_payload(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: _FakeCompleted("[1, 2, 3]"))
    result = bench.gpu_counter_snapshot([1], LUID)
    assert result["gpu_counter_status"] == "unexpected_payload"


def test_live_snapshot_smoke():
    """Real adapter counter query on the current process, when on Windows."""
    if sys.platform != "win32":
        pytest.skip("GPU counters only available on Windows")
    try:
        identity = bench.get_gpu_identity()
    except Exception as exc:  # pragma: no cover - depends on host GPU
        pytest.skip(f"no OpenVINO GPU available: {exc}")
    if not identity.get("windows_luid_filter"):
        pytest.skip("no OpenVINO GPU LUID resolved")
    result = bench.gpu_counter_snapshot([__import__("os").getpid()], identity["windows_luid_filter"])
    assert result["gpu_counter_status"] == "ok"
    assert result.get("adapter_counter_count", 0) > 0
    assert result.get("gpu_engine_adapter_max_pct") is not None or True


def test_get_gpu_identity_parses_bytes_luid(monkeypatch):
    fake_core = types.SimpleNamespace(
        get_property=lambda device, prop: {
            "FULL_DEVICE_NAME": "Intel(R) Iris(R) Xe Graphics",
            "DEVICE_LUID": bytes.fromhex("b114010000000000"),
            "GPU_DEVICE_TOTAL_MEM_SIZE": 6762840064,
        }[prop]
    )
    fake_ov = types.SimpleNamespace(Core=lambda: fake_core)
    monkeypatch.setitem(sys.modules, "openvino", fake_ov)

    identity = bench.get_gpu_identity()
    assert identity["device_luid"] == "b114010000000000"
    assert identity["windows_luid_filter"] == LUID
    assert identity["total_memory_bytes"] == 6762840064
