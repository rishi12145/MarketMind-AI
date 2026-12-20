"""Runtime telemetry, execution profiles (lightweight vs advanced), model memory lifecycle, and investigation queue."""
from __future__ import annotations

import gc
import os
import sys
import threading
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from backend.security import now_iso
from backend.store import connect

PROFILES: dict[str, dict[str, Any]] = {
    "lightweight": {
        "name": "lightweight",
        "description": "Optimized for 8 GB laptop / 3.67 GiB Docker VM: cloud LLM priority, lazy single-model residency, sequential investigation queue.",
        "max_concurrent_investigations": 1,
        "embedding_batch_size": 16,
        "sentiment_batch_size": 8,
        "unload_models_after_use": True,
        "mutual_exclusion": True,
        "torch_num_threads": 2,
        "provider_priority": ["gemini", "openai", "ollama", "local_hf_cpu"],
        "cloud_max_tokens": 700,
        "local_max_tokens": 64,
    },
    "advanced": {
        "name": "advanced",
        "description": "For >=16 GB RAM / GPU workstations: resident local models, higher batch sizes, concurrent investigations.",
        "max_concurrent_investigations": 3,
        "embedding_batch_size": 64,
        "sentiment_batch_size": 32,
        "unload_models_after_use": False,
        "mutual_exclusion": False,
        "torch_num_threads": 4,
        "provider_priority": ["gemini", "openai", "ollama", "local_hf_cpu"],
        "cloud_max_tokens": 1024,
        "local_max_tokens": 160,
    },
}

_STARTED_AT = time.perf_counter()
_STARTED_ISO = now_iso()
_LOCK = threading.RLock()
_UNLOAD_HOOKS: dict[str, Callable[[], bool]] = {}
_LOADED_MODELS: dict[str, dict[str, Any]] = {}
_MODEL_EVENTS: deque[dict[str, Any]] = deque(maxlen=60)
_LATENCIES: dict[str, deque[float]] = {
    "llm": deque(maxlen=50),
    "embedding": deque(maxlen=50),
    "sentiment": deque(maxlen=50),
    "investigation": deque(maxlen=50),
}
_QUEUE_LOCK = threading.Lock()
_QUEUED_IDS: list[int] = []
_RUNNING_IDS: set[int] = set()
_CONCURRENCY_GATE = threading.Semaphore(1)
_CURRENT_GATE_LIMIT = 1


def get_active_profile_name() -> str:
    env_p = os.getenv("MARKET_PROFILE", "").strip().lower()
    try:
        with closing(connect()) as conn:
            row = conn.execute("SELECT value FROM app_meta WHERE key='execution_profile'").fetchone()
            if row and row["value"] in PROFILES:
                return str(row["value"])
    except Exception:
        pass
    return env_p if env_p in PROFILES else "lightweight"


def set_active_profile_name(name: str) -> dict[str, Any]:
    clean = name.strip().lower()
    if clean not in PROFILES:
        raise ValueError(f"Unsupported profile '{name}'. Choose from {sorted(PROFILES)}")
    with closing(connect()) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO app_meta(key, value) VALUES ('execution_profile', ?)",
            (clean,),
        )
    if clean == "lightweight":
        unload_all_models()
    return get_profile_config()


def get_profile_config() -> dict[str, Any]:
    return dict(PROFILES[get_active_profile_name()])


def get_memory_stats() -> dict[str, Any]:
    rss_mb = None
    peak_mb = None
    cgroup_current_mb = None
    cgroup_limit_mb = None

    status_path = Path("/proc/self/status")
    if status_path.exists():
        try:
            txt = status_path.read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if line.startswith("VmRSS:"):
                    rss_mb = round(int(line.split()[1]) / 1024.0, 2)
                elif line.startswith("VmHWM:"):
                    peak_mb = round(int(line.split()[1]) / 1024.0, 2)
        except OSError:
            pass
    elif sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                rss_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
                peak_mb = round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    for cur_p, max_p in (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if Path(cur_p).exists():
            try:
                cgroup_current_mb = round(int(Path(cur_p).read_text().strip()) / (1024.0 * 1024.0), 2)
                raw_max = Path(max_p).read_text().strip()
                if raw_max.isdigit() and int(raw_max) < (1 << 50):
                    cgroup_limit_mb = round(int(raw_max) / (1024.0 * 1024.0), 2)
                break
            except (OSError, ValueError):
                pass

    return {
        "process_rss_mb": rss_mb,
        "process_peak_mb": peak_mb,
        "container_mem_mb": cgroup_current_mb,
        "container_limit_mb": cgroup_limit_mb,
        "container_mem_pct": round(100.0 * cgroup_current_mb / cgroup_limit_mb, 2)
        if (cgroup_current_mb is not None and cgroup_limit_mb)
        else None,
    }


def get_cpu_stats() -> dict[str, Any]:
    t = os.times()
    uptime = max(0.001, time.perf_counter() - _STARTED_AT)
    cpu_sec = float(t.user + t.system)
    return {
        "cpu_count": os.cpu_count() or 1,
        "process_cpu_seconds": round(cpu_sec, 3),
        "avg_cpu_utilization_pct": round(100.0 * cpu_sec / uptime, 2),
        "uptime_seconds": round(uptime, 2),
    }


def register_model_unloader(name: str, fn: Callable[[], bool]) -> None:
    with _LOCK:
        _UNLOAD_HOOKS[name] = fn


def mark_model_loaded(name: str, detail: str, load_ms: float) -> None:
    mem = get_memory_stats()
    with _LOCK:
        _LOADED_MODELS[name] = {
            "detail": detail,
            "loaded_at": now_iso(),
            "load_ms": round(load_ms, 2),
            "rss_mb_after": mem.get("process_rss_mb"),
        }
        _MODEL_EVENTS.append({
            "model": name,
            "action": "loaded",
            "detail": detail,
            "duration_ms": round(load_ms, 2),
            "rss_mb": mem.get("process_rss_mb"),
            "time": now_iso(),
        })


def mark_model_unloaded(name: str) -> None:
    mem = get_memory_stats()
    with _LOCK:
        _LOADED_MODELS.pop(name, None)
        _MODEL_EVENTS.append({
            "model": name,
            "action": "unloaded",
            "rss_mb": mem.get("process_rss_mb"),
            "time": now_iso(),
        })


def evict_other_models(keep_name: str | None = None) -> list[str]:
    """In lightweight profile, unload other heavy local models before loading a new one."""
    cfg = get_profile_config()
    if not cfg.get("mutual_exclusion"):
        return []
    unloaded = []
    with _LOCK:
        targets = [(n, fn) for n, fn in _UNLOAD_HOOKS.items() if n != keep_name]
    for name, fn in targets:
        try:
            if fn():
                unloaded.append(name)
        except Exception:
            pass
    if unloaded:
        gc.collect()
    return unloaded


def unload_all_models() -> list[str]:
    unloaded = []
    with _LOCK:
        targets = list(_UNLOAD_HOOKS.items())
    for name, fn in targets:
        try:
            if fn():
                unloaded.append(name)
        except Exception:
            pass
    gc.collect()
    return unloaded


def record_latency(kind: str, duration_ms: float) -> None:
    with _LOCK:
        if kind in _LATENCIES:
            _LATENCIES[kind].append(round(float(duration_ms), 2))


def enqueue_investigation(inv_id: int) -> int:
    with _QUEUE_LOCK:
        if inv_id not in _QUEUED_IDS:
            _QUEUED_IDS.append(inv_id)
        return _QUEUED_IDS.index(inv_id) + 1


def acquire_investigation_slot(inv_id: int) -> None:
    global _CONCURRENCY_GATE, _CURRENT_GATE_LIMIT
    limit = int(get_profile_config()["max_concurrent_investigations"])
    with _QUEUE_LOCK:
        if limit != _CURRENT_GATE_LIMIT and not _RUNNING_IDS:
            _CONCURRENCY_GATE = threading.Semaphore(limit)
            _CURRENT_GATE_LIMIT = limit
    _CONCURRENCY_GATE.acquire()
    with _QUEUE_LOCK:
        if inv_id in _QUEUED_IDS:
            _QUEUED_IDS.remove(inv_id)
        _RUNNING_IDS.add(inv_id)


def release_investigation_slot(inv_id: int) -> None:
    with _QUEUE_LOCK:
        _RUNNING_IDS.discard(inv_id)
        if inv_id in _QUEUED_IDS:
            _QUEUED_IDS.remove(inv_id)
    _CONCURRENCY_GATE.release()


def get_runtime_snapshot() -> dict[str, Any]:
    import statistics
    with _LOCK:
        lat_summary = {}
        for k, dq in _LATENCIES.items():
            vals = list(dq)
            lat_summary[k] = {
                "count": len(vals),
                "last_ms": vals[-1] if vals else None,
                "median_ms": round(statistics.median(vals), 2) if vals else None,
                "max_ms": max(vals) if vals else None,
            }
        models = dict(_LOADED_MODELS)
        events = list(_MODEL_EVENTS)[-20:]
    with _QUEUE_LOCK:
        queue_info = {
            "max_concurrent": _CURRENT_GATE_LIMIT,
            "queued_ids": list(_QUEUED_IDS),
            "running_ids": sorted(_RUNNING_IDS),
            "queue_depth": len(_QUEUED_IDS),
        }
    return {
        "started_at": _STARTED_ISO,
        "profile": get_profile_config(),
        "memory": get_memory_stats(),
        "cpu": get_cpu_stats(),
        "loaded_models": models,
        "model_events": events,
        "inference_latencies": lat_summary,
        "investigation_queue": queue_info,
    }
