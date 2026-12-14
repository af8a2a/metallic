"""Bounded Nsight Graphics GPU Trace headless Source/IL export audit tool (Issue #67).

Automates the four minimal experiments from Documentation/NsightHeadlessExportResearch.md:
  1. probe-install: Inspect installed Nsight Graphics CLI help outputs (ngfx.exe --help-all,
     ngfx-capture.exe, ngfx-replay.exe, ngfx-rpc.exe, and any additional ngfx*.exe binaries)
     and NsightGraphicsSDK public headers for offline Source/IL export entries.
  2. run: Execute a bounded, Medium-integrity GPU Trace via NsightCaptureStaging.py with
     --auto-export and --real-time-shader-profiler while keeping shader pipelines, bindings,
     and SPIR-V CaptureSymbols enabled; monitor spawned processes and top-level windows to
     separate (a) no manual click, (b) no Nsight GUI process, and (c) no interactive desktop;
     hash every produced artifact in an external evidence directory (never inside the repo).
  3. classify-exports: Inspect every exported file for module identity, Source/IL lines,
     per-line self samples, stall categories (distinguishing per-line stall attribution from
     range-level counters), and scope; test candidate CSVs against NsightSource.py /
     NsightShaderCsv.py native dialect and produce a capability matrix + vendor gap checklist.
  4. verify-offline-reexport: If an offline CLI export entry is discovered, verify no Nsight
     GUI process is active, re-export 3x from the same archived .ngfx-gputrace, compare
     structured results via NsightSource.compare_repeats, and verify error exit on bad input.
  5. check-perf-capabilities: Verify a metallicctl perf capabilities JSON response keeps
     source_hotspots / shader_summary_export / gpu_trace_metrics_export blocked with reasons.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = ROOT / "LookDev/MaterialSystem/Cases.json"

AUDIT_PROTOCOL = "metallic-nsight-headless-export-audit-v1"
PROBE_PROTOCOL = "metallic-nsight-install-probe-v1"
REEXPORT_PROTOCOL = "metallic-nsight-offline-reexport-v1"

NSIGHT_GUI_EXE_NAMES = frozenset({
    "ngfx-ui.exe",
    "nsight-gfx.exe",
    "nv-nsight-gfx.exe",
    "nsightgraphics.exe",
    "nvnsight.exe",
})

NSIGHT_KNOWN_CLI_EXE_NAMES = frozenset({
    "ngfx.exe",
    "ngfx-capture.exe",
    "ngfx-replay.exe",
    "ngfx-rpc.exe",
})

DISABLING_SHADER_FLAG_PATTERNS = (
    re.compile(r"^--(?:no|disable)-.*shader", re.IGNORECASE),
    re.compile(r"^--(?:no|disable)-.*pipeline", re.IGNORECASE),
    re.compile(r"^--(?:no|disable)-.*binding", re.IGNORECASE),
    re.compile(r"^--(?:no|disable)-.*debug", re.IGNORECASE),
)

KNOWN_METRICS_EXPORT_FILENAMES = frozenset({
    "FRAME.xls",
    "GPUTRACE_FRAME.xls",
    "D3DPERF_EVENTS.xls",
    "GPUTRACE_REGIMES.xls",
    "REPRO_INFO.xls",
})

HELP_INTEREST_KEYWORDS = (
    "export", "shader", "source", "profiler", "debug", "symbol", "binding",
    "pipeline", "disasm", "csv", "xls", "report", "range", "trace", "metric",
    "clock", "arch", "timeout", "duration", "sdk", "headless", "offline",
    "convert", "dump", "sample", "stall",
)

SDK_KNOWN_COLLECTION_SYMBOLS = frozenset({
    "collectShaderInfo",
    "collectExternalShaderDebugInfo",
    "traceShaderBindings",
    "collectShaderPipelines",
    "shaderDebugInfo",
})

SDK_KNOWN_PATH_SYMBOLS = frozenset({
    "NGFX_GPUTrace_GetTraceFileCount",
    "NGFX_GPUTrace_GetTraceFilePath",
    "NGFX_GPUTrace_WaitForTraceFilePath",
    "NGFX_GPUTrace_GetTraceFileCount_Vulkan",
    "NGFX_GPUTrace_GetTraceFilePath_Vulkan",
    "NGFX_GPUTrace_WaitForTraceFilePath_Vulkan",
})

_FLAG_RE = re.compile(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*")
_SPV_MODULE_RE = re.compile(r"\b\S+\.spv\s*\([0-9a-fA-F]{4,}\)")
_SPIRV_OP_RE = re.compile(r"\bOp(?:EntryPoint|Function|Variable|Load|Store|Branch|Image|ExtInst|SelectionMerge|LoopMerge)\b")
_SHADER_SOURCE_EXT_RE = re.compile(r"\.(?:slang|hlsl|glsl|comp|vert|frag|rgen|rchit|rmiss|rahit|spv)\b", re.IGNORECASE)
_RANGE_STALL_TOKEN_RE = re.compile(r"(?:stall|scoreboard|throttle|wait|not_selected|barrier|drain|no_instruction|branch_resolving)", re.IGNORECASE)


def _load_sibling_module(module_name: str, filename: str):
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_STAGING = _load_sibling_module("metallic_nsight_staging_for_audit", "NsightCaptureStaging.py")
_NSIGHT_SOURCE = _load_sibling_module("metallic_nsight_source_for_audit", "NsightSource.py")
_NSIGHT_CSV = _load_sibling_module("metallic_nsight_csv_for_audit", "NsightShaderCsv.py")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return _STAGING.sha256_file(path)


def save_json(path: Path, payload: Any) -> None:
    _STAGING.save_json(path, payload)


def load_json(path: Path) -> Any:
    return _STAGING.load_json(path)


def utc_now_iso() -> str:
    return _STAGING.utc_now_iso()


def ensure_external_output_dir(output_dir: Path, *, repo_root: Path = ROOT, allow_inside_repo: bool = False) -> Path:
    """Reject writing Nsight audit evidence inside the repository working tree by default."""
    resolved = Path(output_dir).resolve()
    repo_resolved = Path(repo_root).resolve()
    if not allow_inside_repo:
        try:
            resolved.relative_to(repo_resolved)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Evidence output directory must be outside the repository tree "
                f"(got '{resolved}' inside '{repo_resolved}')"
            )
    return resolved


# ---------------------------------------------------------------------------
# Win32 session, process, and top-level window inspection
# ---------------------------------------------------------------------------

if os.name == "nt":
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _USER32 = ctypes.WinDLL("user32", use_last_error=True)

    _TH32CS_SNAPPROCESS = 0x00000002
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _UOI_FLAGS = 1
    _UOI_NAME = 2
    _WSF_VISIBLE = 0x0001

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _USEROBJECTFLAGS(ctypes.Structure):
        _fields_ = [
            ("fInherit", wintypes.BOOL),
            ("fReserved", wintypes.BOOL),
            ("dwFlags", wintypes.DWORD),
        ]

    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    _KERNEL32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _KERNEL32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _KERNEL32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _KERNEL32.Process32FirstW.restype = wintypes.BOOL
    _KERNEL32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _KERNEL32.Process32NextW.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    _KERNEL32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
    _KERNEL32.ProcessIdToSessionId.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    _KERNEL32.ProcessIdToSessionId.restype = wintypes.BOOL
    _KERNEL32.GetCurrentThreadId.argtypes = []
    _KERNEL32.GetCurrentThreadId.restype = wintypes.DWORD

    _USER32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    _USER32.EnumWindows.restype = wintypes.BOOL
    _USER32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _USER32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _USER32.IsWindowVisible.argtypes = [wintypes.HWND]
    _USER32.IsWindowVisible.restype = wintypes.BOOL
    _USER32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _USER32.GetWindowTextLengthW.restype = ctypes.c_int
    _USER32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _USER32.GetWindowTextW.restype = ctypes.c_int
    _USER32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _USER32.GetClassNameW.restype = ctypes.c_int
    _USER32.GetProcessWindowStation.argtypes = []
    _USER32.GetProcessWindowStation.restype = wintypes.HANDLE
    _USER32.GetThreadDesktop.argtypes = [wintypes.DWORD]
    _USER32.GetThreadDesktop.restype = wintypes.HANDLE
    _USER32.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    _USER32.GetUserObjectInformationW.restype = wintypes.BOOL


def _query_image_path_for_pid(pid: int) -> str | None:
    if os.name != "nt" or pid <= 0:
        return None
    handle = _KERNEL32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        buf_len = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if _KERNEL32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
            return buf.value
        return None
    finally:
        _KERNEL32.CloseHandle(handle)


def _query_user_object_name(handle: int | None) -> str | None:
    if os.name != "nt" or not handle:
        return None
    needed = wintypes.DWORD(0)
    _USER32.GetUserObjectInformationW(handle, _UOI_NAME, None, 0, ctypes.byref(needed))
    if needed.value == 0:
        return None
    buf = ctypes.create_unicode_buffer((needed.value // 2) + 2)
    if _USER32.GetUserObjectInformationW(handle, _UOI_NAME, buf, needed.value, ctypes.byref(needed)):
        return buf.value
    return None


def query_desktop_session_info() -> dict[str, Any]:
    """Return factual Windows session & window-station properties (never guessing headless)."""
    if os.name != "nt":
        return {
            "platform": platform.system(),
            "sessionId": None,
            "windowStation": None,
            "desktopName": None,
            "windowStationVisible": None,
            "interactiveDesktopSession": None,
        }
    session_id_val = wintypes.DWORD(0)
    session_id = (
        int(session_id_val.value)
        if _KERNEL32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session_id_val))
        else None
    )
    winsta = _USER32.GetProcessWindowStation()
    winsta_name = _query_user_object_name(winsta)
    winsta_visible: bool | None = None
    if winsta:
        flags = _USEROBJECTFLAGS()
        needed = wintypes.DWORD(0)
        if _USER32.GetUserObjectInformationW(
            winsta, _UOI_FLAGS, ctypes.byref(flags), ctypes.sizeof(flags), ctypes.byref(needed)
        ):
            winsta_visible = bool(flags.dwFlags & _WSF_VISIBLE)
    desktop = _USER32.GetThreadDesktop(_KERNEL32.GetCurrentThreadId())
    desktop_name = _query_user_object_name(desktop)
    interactive = bool(
        (winsta_name and winsta_name.casefold() == "winsta0")
        or winsta_visible is True
        or (session_id is not None and session_id != 0)
    )
    return {
        "platform": "Windows",
        "sessionId": session_id,
        "windowStation": winsta_name,
        "desktopName": desktop_name,
        "windowStationVisible": winsta_visible,
        "interactiveDesktopSession": interactive,
    }


def snapshot_running_processes() -> dict[int, dict[str, Any]]:
    """Return {pid: {pid, parentPid, exeName, imagePath}} for current Windows processes."""
    if os.name != "nt":
        return {}
    snap = _KERNEL32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == _INVALID_HANDLE_VALUE:
        return {}
    processes: dict[int, dict[str, Any]] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _KERNEL32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            pid = int(entry.th32ProcessID)
            exe_name = entry.szExeFile
            processes[pid] = {
                "pid": pid,
                "parentPid": int(entry.th32ParentProcessID),
                "exeName": exe_name,
                "imagePath": _query_image_path_for_pid(pid),
            }
            ok = _KERNEL32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _KERNEL32.CloseHandle(snap)
    return processes


def snapshot_top_level_windows(process_map: dict[int, dict[str, Any]] | None = None) -> dict[tuple[int, int], dict[str, Any]]:
    """Return {(hwnd, pid): window_info} for all current top-level desktop windows."""
    if os.name != "nt":
        return {}
    procs = process_map if process_map is not None else snapshot_running_processes()
    windows: dict[tuple[int, int], dict[str, Any]] = {}

    def _callback(hwnd: int, _lparam: int) -> bool:
        pid_val = wintypes.DWORD(0)
        _USER32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)
        is_visible = bool(_USER32.IsWindowVisible(hwnd))
        title_len = _USER32.GetWindowTextLengthW(hwnd)
        title = ""
        if title_len > 0:
            title_buf = ctypes.create_unicode_buffer(title_len + 1)
            _USER32.GetWindowTextW(hwnd, title_buf, title_len + 1)
            title = title_buf.value
        class_buf = ctypes.create_unicode_buffer(256)
        _USER32.GetClassNameW(hwnd, class_buf, 256)
        class_name = class_buf.value
        proc = procs.get(pid, {})
        image_path = proc.get("imagePath") or _query_image_path_for_pid(pid)
        exe_name = proc.get("exeName") or (Path(image_path).name if image_path else "")
        windows[(int(hwnd), pid)] = {
            "hwnd": hex(int(hwnd)),
            "pid": pid,
            "exeName": exe_name,
            "imagePath": image_path,
            "className": class_name,
            "title": title,
            "isVisible": is_visible,
        }
        return True

    cb = _WNDENUMPROC(_callback)
    _USER32.EnumWindows(cb, 0)
    return windows


def _path_within_dir(candidate: str | Path | None, root: Path | None) -> bool:
    if not candidate or root is None:
        return False
    try:
        Path(candidate).resolve().relative_to(Path(root).resolve())
        return True
    except (OSError, ValueError):
        return False


def is_nsight_gui_process(
    exe_name: str | None,
    image_path: str | None,
    *,
    nsight_install_root: Path | None = None,
) -> bool:
    name_cf = (exe_name or (Path(image_path).name if image_path else "")).casefold()
    if name_cf in NSIGHT_GUI_EXE_NAMES:
        return True
    if name_cf and "nsight" in name_cf and "ui" in name_cf:
        return True
    if _path_within_dir(image_path, nsight_install_root) and name_cf not in NSIGHT_KNOWN_CLI_EXE_NAMES:
        if "ui" in name_cf or ("gfx" in name_cf and "cli" not in name_cf and name_cf != "ngfx.exe"):
            return True
    return False


def is_nsight_related_process(
    exe_name: str | None,
    image_path: str | None,
    *,
    nsight_install_root: Path | None = None,
) -> bool:
    name_cf = (exe_name or (Path(image_path).name if image_path else "")).casefold()
    if name_cf in NSIGHT_GUI_EXE_NAMES or name_cf in NSIGHT_KNOWN_CLI_EXE_NAMES:
        return True
    if name_cf.startswith("ngfx") or "nsight" in name_cf or "warpviz" in name_cf:
        return True
    return _path_within_dir(image_path, nsight_install_root)


class ProcessAndWindowMonitor:
    """Poll running processes and top-level windows across a capture to record spawns."""

    def __init__(
        self,
        *,
        nsight_install_root: Path | None = None,
        target_exe: Path | None = None,
        poll_interval_seconds: float = 0.1,
        process_snapshot_fn: Callable[[], dict[int, dict[str, Any]]] | None = None,
        window_snapshot_fn: Callable[[dict[int, dict[str, Any]] | None], dict[tuple[int, int], dict[str, Any]]] | None = None,
    ) -> None:
        self.nsight_install_root = Path(nsight_install_root).resolve() if nsight_install_root else None
        self.target_exe = Path(target_exe).resolve() if target_exe else None
        self.poll_interval_seconds = poll_interval_seconds
        self._proc_snap = process_snapshot_fn or snapshot_running_processes
        self._win_snap = window_snapshot_fn or snapshot_top_level_windows

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._before_pids: set[int] = set()
        self._before_windows: set[tuple[int, int]] = set()
        self._before_nsight_gui_pids: list[dict[str, Any]] = []
        self._new_processes: dict[int, dict[str, Any]] = {}
        self._new_windows: dict[tuple[int, int], dict[str, Any]] = {}
        self._after_nsight_gui_pids: list[dict[str, Any]] = []
        self._poll_samples = 0

    def start(self) -> None:
        procs = self._proc_snap()
        wins = self._win_snap(procs)
        self._before_pids = set(procs.keys())
        self._before_windows = set(wins.keys())
        self._before_nsight_gui_pids = [
            rec for rec in procs.values()
            if is_nsight_gui_process(rec.get("exeName"), rec.get("imagePath"), nsight_install_root=self.nsight_install_root)
        ]
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="nsight-proc-win-monitor", daemon=True)
        self._thread.start()

    def _record_sample(self) -> dict[int, dict[str, Any]]:
        procs = self._proc_snap()
        wins = self._win_snap(procs)
        self._poll_samples += 1
        now = utc_now_iso()
        for pid, rec in procs.items():
            if pid not in self._before_pids and pid not in self._new_processes:
                self._new_processes[pid] = {**rec, "firstObservedUtc": now, "source": "process-snapshot"}
        for key, wrec in wins.items():
            if key not in self._before_windows:
                existing = self._new_windows.get(key)
                if existing is None:
                    self._new_windows[key] = {**wrec, "firstObservedUtc": now}
                else:
                    # Upgrade visibility/title if a newly created window became visible or updated title.
                    if wrec.get("isVisible") and not existing.get("isVisible"):
                        existing["isVisible"] = True
                    if wrec.get("title") and not existing.get("title"):
                        existing["title"] = wrec["title"]
        return procs

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._record_sample()
            except Exception:
                pass
            self._stop.wait(self.poll_interval_seconds)

    def stop(self, *, job_observed_processes: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        after_procs = self._record_sample()
        self._after_nsight_gui_pids = [
            rec for rec in after_procs.values()
            if is_nsight_gui_process(rec.get("exeName"), rec.get("imagePath"), nsight_install_root=self.nsight_install_root)
        ]
        return summarize_process_and_window_inventory(
            before_nsight_gui=self._before_nsight_gui_pids,
            after_nsight_gui=self._after_nsight_gui_pids,
            snapshot_new_processes=list(self._new_processes.values()),
            job_observed_processes=job_observed_processes,
            new_windows=list(self._new_windows.values()),
            nsight_install_root=self.nsight_install_root,
            target_exe=self.target_exe,
            poll_samples=self._poll_samples,
        )


def summarize_process_and_window_inventory(
    *,
    before_nsight_gui: Sequence[dict[str, Any]],
    after_nsight_gui: Sequence[dict[str, Any]],
    snapshot_new_processes: Sequence[dict[str, Any]],
    job_observed_processes: Sequence[dict[str, Any]],
    new_windows: Sequence[dict[str, Any]],
    nsight_install_root: Path | None = None,
    target_exe: Path | None = None,
    poll_samples: int = 0,
) -> dict[str, Any]:
    """Merge Win32 Job Object and snapshot inventories and classify Nsight GUI vs target windows."""
    by_pid: dict[int, dict[str, Any]] = {}
    for rec in snapshot_new_processes:
        pid = int(rec["pid"])
        by_pid[pid] = dict(rec)
    for rec in job_observed_processes:
        pid = int(rec["pid"])
        image_path = rec.get("imagePath")
        exe_name = Path(image_path).name if image_path else ""
        merged = by_pid.get(pid, {"pid": pid, "exeName": exe_name, "imagePath": image_path})
        if image_path and not merged.get("imagePath"):
            merged["imagePath"] = image_path
        if exe_name and not merged.get("exeName"):
            merged["exeName"] = exe_name
        merged["inJobObject"] = True
        merged["matchedTarget"] = bool(rec.get("matchedTarget"))
        merged["tokenIntegrity"] = rec.get("tokenIntegrity")
        merged["source"] = "job-object+snapshot" if pid in by_pid else "job-object"
        by_pid[pid] = merged

    target_name_cf = target_exe.name.casefold() if target_exe else None
    merged_processes: list[dict[str, Any]] = []
    nsight_cli_processes: list[dict[str, Any]] = []
    nsight_gui_processes: list[dict[str, Any]] = []
    target_processes: list[dict[str, Any]] = []

    for pid in sorted(by_pid):
        rec = by_pid[pid]
        exe_name = rec.get("exeName") or (Path(rec["imagePath"]).name if rec.get("imagePath") else "")
        image_path = rec.get("imagePath")
        is_gui = is_nsight_gui_process(exe_name, image_path, nsight_install_root=nsight_install_root)
        is_nsight = is_nsight_related_process(exe_name, image_path, nsight_install_root=nsight_install_root)
        is_target = bool(rec.get("matchedTarget")) or (
            target_name_cf is not None and exe_name.casefold() == target_name_cf
        )
        enriched = {
            **rec,
            "exeName": exe_name,
            "isNsightRelated": is_nsight,
            "isNsightGuiProcess": is_gui,
            "isTargetProcess": is_target,
        }
        merged_processes.append(enriched)
        if is_gui:
            nsight_gui_processes.append(enriched)
        elif is_nsight:
            nsight_cli_processes.append(enriched)
        if is_target:
            target_processes.append(enriched)

    classified_windows: list[dict[str, Any]] = []
    nsight_windows: list[dict[str, Any]] = []
    nsight_visible_windows: list[dict[str, Any]] = []
    target_windows: list[dict[str, Any]] = []
    for win in new_windows:
        exe_name = win.get("exeName") or ""
        image_path = win.get("imagePath")
        title_lower = (win.get("title") or "").lower()
        is_nsight_win = (
            is_nsight_related_process(exe_name, image_path, nsight_install_root=nsight_install_root)
            or "nsight graphics" in title_lower
        )
        is_gui_win = (
            is_nsight_gui_process(exe_name, image_path, nsight_install_root=nsight_install_root)
            or (is_nsight_win and bool(win.get("isVisible")))
        )
        is_target_win = target_name_cf is not None and exe_name.casefold() == target_name_cf
        entry = {
            **win,
            "isNsightWindow": is_nsight_win,
            "isNsightGuiWindow": is_gui_win,
            "isTargetAppWindow": is_target_win,
        }
        classified_windows.append(entry)
        if is_nsight_win:
            nsight_windows.append(entry)
            if entry.get("isVisible"):
                nsight_visible_windows.append(entry)
        if is_target_win:
            target_windows.append(entry)

    return {
        "pollSamples": poll_samples,
        "preExistingNsightGuiProcesses": list(before_nsight_gui),
        "postRunNsightGuiProcesses": list(after_nsight_gui),
        "newProcesses": merged_processes,
        "nsightCliProcesses": nsight_cli_processes,
        "nsightGuiProcesses": nsight_gui_processes,
        "targetProcesses": target_processes,
        "newWindows": classified_windows,
        "nsightWindows": nsight_windows,
        "nsightVisibleWindows": nsight_visible_windows,
        "targetAppWindows": target_windows,
    }


def evaluate_headless_properties(
    *,
    capture_succeeded: bool,
    inventory: dict[str, Any],
    session_info: dict[str, Any],
) -> dict[str, Any]:
    """Explicitly separate the three independent headless properties (AC1)."""
    no_nsight_gui = (
        len(inventory.get("nsightGuiProcesses", [])) == 0
        and len(inventory.get("nsightVisibleWindows", [])) == 0
    )
    interactive = session_info.get("interactiveDesktopSession")
    if interactive is False:
        no_interactive_verified = bool(capture_succeeded and no_nsight_gui)
        no_interactive_reason = (
            f"Executed in non-interactive session (sessionId={session_info.get('sessionId')}, "
            f"windowStation={session_info.get('windowStation')})."
        )
    else:
        no_interactive_verified = False
        no_interactive_reason = (
            f"Executed inside an interactive desktop session (sessionId={session_info.get('sessionId')}, "
            f"windowStation={session_info.get('windowStation')}, desktop={session_info.get('desktopName')}); "
            "hidden windows or zero GUI spawns cannot prove non-interactive/Session-0 independence."
        )
    return {
        "noManualClick": {
            "verified": bool(capture_succeeded),
            "basis": "Bounded CLI invocation completed end-to-end without interactive user input."
            if capture_succeeded
            else "Bounded CLI capture did not complete cleanly.",
        },
        "noNsightGuiProcess": {
            "verified": bool(capture_succeeded and no_nsight_gui),
            "nsightGuiProcessCount": len(inventory.get("nsightGuiProcesses", [])),
            "nsightVisibleWindowCount": len(inventory.get("nsightVisibleWindows", [])),
            "nsightHiddenWindowCount": len(inventory.get("nsightWindows", []))
            - len(inventory.get("nsightVisibleWindows", [])),
            "targetAppWindowCount": len(inventory.get("targetAppWindows", [])),
            "basis": "Observed zero Nsight GUI processes and zero visible Nsight top-level windows across Job Object + Win32 snapshot polling."
            if no_nsight_gui
            else "Observed an Nsight GUI process or visible Nsight top-level window during capture.",
        },
        "noInteractiveDesktop": {
            "verified": no_interactive_verified,
            "session": session_info,
            "basis": no_interactive_reason,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 1A: Installation CLI & SDK header probe
# ---------------------------------------------------------------------------

def parse_cli_help_flags(help_text: str) -> dict[str, Any]:
    """Extract CLI flags and relevant help lines from an ngfx* --help/--help-all dump."""
    flags = sorted(set(_FLAG_RE.findall(help_text)))
    relevant_flags = [
        flag for flag in flags
        if any(keyword in flag.lower() for keyword in HELP_INTEREST_KEYWORDS)
    ]
    relevant_lines: list[str] = []
    for raw_line in help_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if any(tok in lower for tok in (
            "--auto-export", "--real-time-shader-profiler", "source", "shader",
            "disasm", "export", "csv", "debug-info", "pipeline", "binding", "gputrace",
        )):
            relevant_lines.append(stripped)

    # Detect explicit Source/IL offline export flags (never treat --auto-export alone as Source/IL).
    candidate_offline_source_export_flags = [
        flag for flag in flags
        if (
            ("export" in flag.lower() and any(tok in flag.lower() for tok in ("source", "shader", "il", "disasm", "csv", "sample")))
            or ("source" in flag.lower() and any(tok in flag.lower() for tok in ("csv", "dump", "export")))
            or ("shader-profiler" in flag.lower() and "export" in flag.lower())
        )
    ]
    return {
        "totalFlagCount": len(flags),
        "relevantFlags": relevant_flags,
        "hasAutoExport": "--auto-export" in flags,
        "hasRealTimeShaderProfiler": "--real-time-shader-profiler" in flags,
        "candidateOfflineSourceExportFlags": candidate_offline_source_export_flags,
        "relevantLineCount": len(relevant_lines),
        "relevantLinesPreview": relevant_lines[:80],
    }


def scan_nsight_sdk_headers(sdk_parent_dir: Path) -> dict[str, Any]:
    """Inspect installed NsightGraphicsSDK public headers for collection vs offline export APIs."""
    sdk_parent_dir = Path(sdk_parent_dir)
    if not sdk_parent_dir.is_dir():
        return {
            "found": False,
            "sdkParentDir": str(sdk_parent_dir),
            "versions": [],
            "offlineSourceIlApiFound": False,
        }

    versions_out: list[dict[str, Any]] = []
    any_candidate_api = False
    for version_dir in sorted(p for p in sdk_parent_dir.iterdir() if p.is_dir()):
        include_dir = version_dir / "include"
        header_root = include_dir if include_dir.is_dir() else version_dir
        headers = sorted(header_root.rglob("*.h"))
        header_records = []
        collection_symbols: set[str] = set()
        path_symbols: set[str] = set()
        candidate_analysis_or_export_lines: list[dict[str, Any]] = []
        ngfx_functions: list[str] = []

        for header in headers:
            text = header.read_text(encoding="utf-8", errors="replace")
            rel = header.relative_to(version_dir).as_posix()
            header_records.append({
                "relativePath": rel,
                "sizeBytes": header.stat().st_size,
                "sha256": sha256_file(header),
            })
            for sym in SDK_KNOWN_COLLECTION_SYMBOLS:
                if re.search(rf"\b{re.escape(sym)}\b", text):
                    collection_symbols.add(sym)
            for sym in SDK_KNOWN_PATH_SYMBOLS:
                if re.search(rf"\b{re.escape(sym)}\b", text):
                    path_symbols.add(sym)

            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                line = raw_line.strip()
                if not line or line.startswith("//") or line.startswith("/*") or line.startswith("*"):
                    continue
                for fn_match in re.finditer(r"\b(NGFX_[A-Za-z0-9_]+)\s*\(", line):
                    fn_name = fn_match.group(1)
                    if fn_name not in ngfx_functions:
                        ngfx_functions.append(fn_name)
                lower = line.lower()
                if any(tok in lower for tok in ("export", "disasm", "hotspot", "pc_sample", "pcsample", "source_line", "stall_reason", "csv")):
                    # Exclude standard DLL import/export macros (NGFX_EXPORT / __declspec(dllexport)).
                    if re.search(r"\b(?:dllexport|dllimport|NGFX_[A-Z0-9_]*EXPORT[A-Z0-9_]*)\b", line):
                        continue
                    candidate_analysis_or_export_lines.append({
                        "header": rel,
                        "line": line_no,
                        "text": line[:200],
                    })

        if candidate_analysis_or_export_lines:
            any_candidate_api = True
        versions_out.append({
            "version": version_dir.name,
            "path": str(version_dir.resolve()),
            "headerCount": len(header_records),
            "headers": header_records,
            "collectionControlSymbols": sorted(collection_symbols),
            "tracePathSymbols": sorted(path_symbols),
            "ngfxFunctionCount": len(ngfx_functions),
            "ngfxFunctions": ngfx_functions[:120],
            "candidateAnalysisOrExportLines": candidate_analysis_or_export_lines[:60],
        })

    return {
        "found": bool(versions_out),
        "sdkParentDir": str(sdk_parent_dir.resolve()),
        "versions": versions_out,
        "offlineSourceIlApiFound": any_candidate_api,
    }


def probe_nsight_installation(
    *,
    output_dir: Path | None = None,
    ngfx_path: Path | None = None,
    nsight_root: Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Probe installed Nsight Graphics CLI help outputs and NsightGraphicsSDK headers."""
    tools = _STAGING.discover_nsight_tools(ngfx_path=ngfx_path, nsight_root=nsight_root)
    ngfx = tools["ngfx"]
    if ngfx is None:
        raise FileNotFoundError("Nsight Graphics ngfx.exe was not found; pass --ngfx or --nsight-root")

    ngfx = Path(ngfx).resolve()
    host_dir = ngfx.parent
    install_root = host_dir.parent.parent if host_dir.parent.name.casefold() == "host" else host_dir.parent
    nsight_meta = _STAGING.query_nsight_metadata(ngfx, tools["ngfxReplay"], activity="GPU Trace Profiler")

    probe_dir: Path | None = None
    if output_dir is not None:
        probe_dir = Path(output_dir).resolve()
        probe_dir.mkdir(parents=True, exist_ok=True)

    # Probe every ngfx*.exe in host_dir so any newly added CLI binary in newer Nsight releases is caught.
    host_exes = sorted(host_dir.glob("*.exe"), key=lambda p: p.name.casefold())
    cli_probes: list[dict[str, Any]] = []
    any_candidate_cli_flag = False
    unknown_ngfx_exes: list[str] = []

    for exe in host_exes:
        name_cf = exe.name.casefold()
        if not (name_cf.startswith("ngfx") or name_cf in NSIGHT_KNOWN_CLI_EXE_NAMES):
            continue
        if name_cf in NSIGHT_GUI_EXE_NAMES:
            continue
        if name_cf not in NSIGHT_KNOWN_CLI_EXE_NAMES:
            unknown_ngfx_exes.append(exe.name)
        help_arg = "--help-all" if name_cf == "ngfx.exe" else "--help"
        completed = runner(
            [str(exe), help_arg],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        combined = "\n".join(part for part in (completed.stdout or "", completed.stderr or "") if part)
        parsed = parse_cli_help_flags(combined)
        if parsed["candidateOfflineSourceExportFlags"]:
            any_candidate_cli_flag = True

        log_path: str | None = None
        log_sha: str | None = None
        if probe_dir is not None:
            safe_name = exe.stem.lower() + ("-help-all.txt" if help_arg == "--help-all" else "-help.txt")
            target_log = probe_dir / safe_name
            target_log.write_text(combined, encoding="utf-8")
            log_path = str(target_log)
            log_sha = sha256_file(target_log)

        # Note: ngfx.exe --help-all legitimately exits with code 1 while emitting full help text.
        help_succeeded = (completed.returncode == 0 or (name_cf == "ngfx.exe" and completed.returncode == 1)) and len(combined.strip()) > 0
        cli_probes.append({
            "executable": exe.name,
            "path": str(exe),
            "sha256": sha256_file(exe),
            "command": [str(exe), help_arg],
            "exitCode": int(completed.returncode),
            "helpOutputReceived": help_succeeded,
            "outputBytes": len(combined.encode("utf-8")),
            "helpLogPath": log_path,
            "helpLogSha256": log_sha,
            "parsed": parsed,
        })

    sdk_scan = scan_nsight_sdk_headers(install_root / "SDKs" / "NsightGraphicsSDK")
    report = {
        "protocol": PROBE_PROTOCOL,
        "timestampUtc": utc_now_iso(),
        "installRoot": str(install_root),
        "hostDirectory": str(host_dir),
        "hostExecutables": [exe.name for exe in host_exes],
        "unknownNgfxCliExecutables": unknown_ngfx_exes,
        "nsight": nsight_meta,
        "cliProbes": cli_probes,
        "sdkScan": sdk_scan,
        "offlineSourceIlCliCandidateFound": bool(any_candidate_cli_flag or sdk_scan["offlineSourceIlApiFound"]),
    }
    if probe_dir is not None:
        save_json(probe_dir / "InstallProbe.json", report)
    return report


# ---------------------------------------------------------------------------
# Experiment 2 & 3: Export inventory & AC2 content classification
# ---------------------------------------------------------------------------

def _decode_text_best_effort(raw: bytes) -> tuple[str, str]:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def _parse_delimited_preview(text: str) -> tuple[str | None, list[list[str]]]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None, []
    sample = "\n".join(lines[:40])
    tab_count = sample.count("\t")
    comma_count = sample.count(",")
    if tab_count == 0 and comma_count == 0:
        return None, [[line] for line in lines]
    delimiter = "\t" if tab_count >= comma_count else ","
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    except csv.Error:
        return delimiter, [[line] for line in lines]
    return delimiter, [row for row in rows if any(cell.strip() for cell in row)]


def classify_export_file(path: Path, *, root_dir: Path) -> dict[str, Any]:
    """Inspect one file produced in a capture/export directory against AC2 criteria."""
    path = Path(path).resolve()
    rel = path.relative_to(Path(root_dir).resolve()).as_posix()
    raw = path.read_bytes()
    size_bytes = len(raw)
    digest = sha256_bytes(raw)
    suffix = path.suffix.lower()

    base: dict[str, Any] = {
        "relativePath": rel,
        "name": path.name,
        "sizeBytes": size_bytes,
        "sha256": digest,
        "suffix": suffix,
    }

    if suffix == ".ngfx-gputrace":
        return {
            **base,
            "role": "gputrace-archive",
            "classification": "gputrace-archive",
            "ac2": None,
        }
    if suffix == ".ngfx-capture":
        return {
            **base,
            "role": "graphics-capture-archive",
            "classification": "graphics-capture-archive",
            "ac2": None,
        }

    # First check strict native Source/IL dialect via NsightSource.py / NsightShaderCsv.py.
    native_valid = False
    native_summary: dict[str, Any] | None = None
    native_error: str | None = None
    try:
        parsed_native = _NSIGHT_SOURCE.normalize(
            raw,
            {"version": 1, "dialect": _NSIGHT_CSV.DIALECT, "raw_sha256": digest},
            {},
        )
        shader_rows = _NSIGHT_SOURCE.shaders(parsed_native)
        native_valid = True
        native_summary = {
            "dialect": parsed_native["dialect"],
            "shaderCount": len(shader_rows),
            "modules": [s["module"] for s in shader_rows],
            "ilRowCount": sum(1 for r in parsed_native["rows"] if r["representation"] == "il"),
            "sourceRowCount": sum(1 for r in parsed_native["rows"] if r["representation"] == "source"),
            "totalIlSelfSamples": sum(
                s["il_self_samples"] for s in shader_rows if s["il_self_samples"] is not None
            ),
            "hasPerLineStallCategories": any(bool(r.get("stalls")) for r in parsed_native["rows"]),
        }
    except Exception as exc:
        native_error = str(exc)

    text, encoding = _decode_text_best_effort(raw)
    delimiter, rows = _parse_delimited_preview(text)
    header = rows[0] if rows else []
    header_lower = [cell.strip().lower() for cell in header]

    # Collect any repeated "#" headers (Nsight Source/IL CSV puts "#" in col 0 for both Source & IL tables).
    hash_headers = [row for row in rows if row and row[0].strip() == "#"]

    # Evaluate the 5 AC2 content criteria explicitly.
    has_spv_module = bool(_SPV_MODULE_RE.search(text)) or bool(re.search(r"\bOpEntryPoint\b", text))
    has_module_header = any(
        col in ("module", "shader", "shader module", "entry", "entry point", "spirv", "shader hash")
        for col in header_lower
    )
    module_identity = native_valid or has_spv_module or has_module_header

    has_source_il_header = (
        ("#" in header_lower and "source" in header_lower)
        or (any(col in ("file", "source", "code", "disassembly", "sass", "il") for col in header_lower)
            and any(col in ("line", "#", "pc", "address", "offset") for col in header_lower))
    )
    has_spirv_or_shader_lines = bool(_SPIRV_OP_RE.search(text)) or (
        has_source_il_header and bool(_SHADER_SOURCE_EXT_RE.search(text))
    )
    source_or_il_lines = native_valid or has_spirv_or_shader_lines

    has_per_line_samples_header = any(
        col in ("samples", "self samples", "pc samples", "warp samples", "total samples")
        for col in header_lower
    ) or any(
        any(cell.strip().lower() in ("samples", "self samples") for cell in hrow)
        for hrow in hash_headers
    )
    self_samples = native_valid or (has_per_line_samples_header and (module_identity or source_or_il_lines))

    has_per_line_stall_headers = any(
        "top stall" in col or col in ("stall reason", "stall category", "stall type")
        for col in header_lower
    ) or any(
        any("top stall" in cell.strip().lower() for cell in hrow)
        for hrow in hash_headers
    )
    range_level_stall_columns = [
        col for col in header if _RANGE_STALL_TOKEN_RE.search(col)
    ]

    # Scope characterization.
    scope_kind = "unknown"
    scope_details: dict[str, Any] = {}
    if native_valid:
        scope_kind = "shader-source-il-table"
        scope_details = {"modules": native_summary["modules"]} if native_summary else {}
    elif path.name == "REPRO_INFO.xls":
        scope_kind = "capture-repro-metadata"
        repro_kv = {row[0].strip(): row[1].strip() for row in rows if len(row) >= 2 and row[0].strip()}
        scope_details = {"keys": sorted(repro_kv.keys()), "values": repro_kv}
    elif path.name in ("D3DPERF_EVENTS.xls", "GPUTRACE_REGIMES.xls") or (
        header_lower and header_lower[0] in ("event_text", "flattened_event_name")
    ):
        scope_kind = "gpu-trace-event-or-regime-range"
        scope_details = {"rowCount": max(0, len(rows) - 1), "firstColumn": header[0] if header else None}
    elif path.name in ("FRAME.xls", "GPUTRACE_FRAME.xls"):
        scope_kind = "frame-level-metrics"
        scope_details = {"rowCount": max(0, len(rows) - 1), "columnCount": len(header)}

    ac2 = {
        "moduleIdentity": module_identity,
        "sourceOrIlLines": source_or_il_lines,
        "selfSamples": self_samples,
        "perLineStallCategories": native_valid or has_per_line_stall_headers,
        "rangeLevelStallCounters": bool(range_level_stall_columns),
        "rangeLevelStallColumnCount": len(range_level_stall_columns),
        "scopeKind": scope_kind,
        "scopeDetails": scope_details,
    }

    if native_valid:
        classification = "nsight-source-il-csv"
    elif module_identity or source_or_il_lines or self_samples or has_per_line_stall_headers:
        classification = "candidate-shader-profiler-export"
    elif path.name in KNOWN_METRICS_EXPORT_FILENAMES or scope_kind in (
        "capture-repro-metadata",
        "gpu-trace-event-or-regime-range",
        "frame-level-metrics",
    ):
        classification = "metrics-table"
    else:
        classification = "other-export"

    return {
        **base,
        "role": "exported-file",
        "classification": classification,
        "encoding": encoding,
        "delimiter": "tab" if delimiter == "\t" else ("comma" if delimiter == "," else None),
        "rowCount": len(rows),
        "columnCount": len(header),
        "headerColumns": header[:80],
        "headerTruncated": len(header) > 80,
        "nativeSourceIlCsvValid": native_valid,
        "nativeSourceIlSummary": native_summary,
        "nativeSourceIlRejectionReason": None if native_valid else native_error,
        "ac2": ac2,
    }


def classify_exports_directory(
    directory: Path,
    *,
    nsight_version: str | None = None,
    driver_version: str | None = None,
    gpu_name: str | None = None,
    sdk_versions: Sequence[str] = (),
    ngfx_command: Sequence[str] = (),
    offline_cli_candidate_found: bool = False,
) -> dict[str, Any]:
    """Classify all files under an Nsight GPU Trace capture/export directory (AC2 + AC3 checklist)."""
    root = Path(directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Capture/export directory not found: {root}")

    files = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())
    entries = [classify_export_file(p, root_dir=root) for p in files]
    traces = [e for e in entries if e["role"] == "gputrace-archive"]
    exported = [e for e in entries if e["role"] == "exported-file"]

    native_source_files = [e for e in exported if e["classification"] == "nsight-source-il-csv"]
    candidate_source_files = [e for e in exported if e["classification"] == "candidate-shader-profiler-export"]
    metrics_files = [e for e in exported if e["classification"] == "metrics-table"]
    other_files = [e for e in exported if e["classification"] == "other-export"]

    aggregate_ac2 = {
        "moduleIdentityPresent": any(e["ac2"]["moduleIdentity"] for e in exported if e["ac2"]),
        "sourceOrIlLinesPresent": any(e["ac2"]["sourceOrIlLines"] for e in exported if e["ac2"]),
        "selfSamplesPresent": any(e["ac2"]["selfSamples"] for e in exported if e["ac2"]),
        "perLineStallCategoriesPresent": any(e["ac2"]["perLineStallCategories"] for e in exported if e["ac2"]),
        "rangeLevelStallCountersPresent": any(e["ac2"]["rangeLevelStallCounters"] for e in exported if e["ac2"]),
        "scopesObserved": sorted({e["ac2"]["scopeKind"] for e in exported if e["ac2"]}),
    }

    if native_source_files:
        verdict = "native-source-il-exported"
        source_il_export_status = "supported-unverified"
        summary = (
            f"Discovered {len(native_source_files)} exported file(s) matching Nsight Source/IL native dialect "
            f"({_NSIGHT_CSV.DIALECT}); requires 3x offline re-export verification before promoting to verified."
        )
    elif candidate_source_files:
        verdict = "candidate-unparsed-source-il-exported"
        source_il_export_status = "supported-unverified"
        summary = (
            f"Discovered {len(candidate_source_files)} candidate shader-profiler export file(s) not matching "
            f"{_NSIGHT_CSV.DIALECT}; inspect schema before claiming Source/IL export support."
        )
    elif metrics_files or other_files:
        verdict = "metrics-only"
        source_il_export_status = "blocked"
        summary = (
            f"--auto-export with --real-time-shader-profiler produced {len(exported)} file(s) "
            f"({len(metrics_files)} metrics/repro table(s), {len(other_files)} other file(s)) with ZERO "
            "shader module identity, Source/IL lines, per-line self samples, or per-line stall categories."
        )
    else:
        verdict = "no-exports-produced"
        source_il_export_status = "blocked"
        summary = "No exported files were produced in the capture directory."

    gap_record = None
    vendor_checklist = None
    if verdict in ("metrics-only", "no-exports-produced") and not offline_cli_candidate_found:
        gap_record = {
            "nsightVersion": nsight_version,
            "driverVersion": driver_version,
            "gpuName": gpu_name,
            "sdkVersions": list(sdk_versions),
            "configuration": {
                "activity": "GPU Trace Profiler",
                "autoExport": "--auto-export" in ngfx_command,
                "realTimeShaderProfiler": "--real-time-shader-profiler" in ngfx_command,
                "shaderPipelinesOrDebugDisabled": any(
                    any(pat.match(arg) for pat in DISABLING_SHADER_FLAG_PATTERNS)
                    for arg in ngfx_command
                ),
            },
            "missingFields": [
                "moduleIdentity (SPIR-V module filename + hash and entry point)",
                "sourceOrIlLines (per-line source file/line and SPIR-V/SASS IL rows)",
                "selfSamples (per-line / per-instruction PC sample counts)",
                "perLineStallCategories (per-line Top Stall Type/Samples attribution)",
                "shaderSelectionScope (queue + range + shader module/entry selection scope)",
            ],
            "note": (
                "Range-level stall counters in GPUTRACE_REGIMES.xls / GPUTRACE_FRAME.xls are aggregate "
                "pass/regime metrics, not per-shader or per-source-line PC sampling."
            ),
        }
        version_label = nsight_version or "installed Nsight Graphics"
        vendor_checklist = {
            "status": "vendor-gap-confirmed",
            "targetVendor": "NVIDIA Nsight Graphics",
            "environment": {
                "os": f"{platform.system()} {platform.release()}",
                "graphicsApi": "Vulkan",
                "gpu": gpu_name,
                "driverVersion": driver_version,
                "nsightVersion": nsight_version,
                "sdkVersions": list(sdk_versions),
            },
            "questions": [
                {
                    "id": "Q1-standalone-gputrace-source-il-cli",
                    "question": (
                        f"Does {version_label} (Windows/Vulkan) provide a supported CLI or public SDK API to export "
                        "Source/IL per-line self samples, stall categories, live registers, and symbol associations "
                        "from an archived .ngfx-gputrace file for a specified shader module/entry, queue, and time range "
                        "without launching the Nsight GUI?"
                    ),
                },
                {
                    "id": "Q2-non-interactive-session-support",
                    "question": (
                        "If such an export entry exists or is planned, does it execute cleanly in a non-interactive "
                        "Windows desktop session (e.g. Session 0 / CI service runner without WinSta0)?"
                    ),
                },
                {
                    "id": "Q3-auto-export-shader-profiler-scope",
                    "question": (
                        "Is --auto-export combined with --real-time-shader-profiler intentionally limited to "
                        "FRAME/GPUTRACE_FRAME/D3DPERF_EVENTS/GPUTRACE_REGIMES/REPRO_INFO metrics tables, or is "
                        "there a documented configuration flag to emit Shader Profiler Source/IL CSV tables?"
                    ),
                },
                {
                    "id": "Q4-integrated-graphics-capture-gputrace",
                    "question": (
                        "Is there a supported offline export API for GPU Trace Shader Profiler results captured "
                        "inside an integrated Graphics Capture (.ngfx-capture) session, or only standalone .ngfx-gputrace?"
                    ),
                },
                {
                    "id": "Q5-stable-schema-and-exit-codes",
                    "question": (
                        "If a headless Source/IL export format is provided, is its CSV/JSON schema versioned with "
                        "explicit shader/range selection metadata and deterministic non-zero error exit codes?"
                    ),
                },
            ],
        }

    return {
        "directory": str(root),
        "traceArchiveCount": len(traces),
        "exportedFileCount": len(exported),
        "metricsTableCount": len(metrics_files),
        "nativeSourceIlCsvCount": len(native_source_files),
        "candidateShaderProfilerExportCount": len(candidate_source_files),
        "otherExportCount": len(other_files),
        "verdict": verdict,
        "sourceIlHeadlessExportStatus": source_il_export_status,
        "summary": summary,
        "ac2Aggregate": aggregate_ac2,
        "traceArchives": traces,
        "exportedFiles": exported,
        "configurationGap": gap_record,
        "vendorIssueChecklist": vendor_checklist,
    }


# ---------------------------------------------------------------------------
# Experiment 1B: Bounded GPU Trace runner (AC1 + AC2)
# ---------------------------------------------------------------------------

def build_three_stage_capability_matrix(
    *,
    collect_verified: bool,
    metrics_export_verified: bool,
    headless_properties: dict[str, Any],
    export_classification: dict[str, Any],
    install_probe: dict[str, Any],
    offline_reexport_verified: bool = False,
) -> list[dict[str, Any]]:
    """Build the Collect / Export / Query capability table using the 4-state vocabulary."""
    no_click = headless_properties["noManualClick"]["verified"]
    no_gui = headless_properties["noNsightGuiProcess"]["verified"]
    no_desktop = headless_properties["noInteractiveDesktop"]["verified"]

    if offline_reexport_verified:
        source_status = "verified"
        source_reason = "3x offline re-export from archived .ngfx-gputrace matched shader/range identity and NsightSource.py schema with no Nsight GUI."
    elif export_classification["sourceIlHeadlessExportStatus"] == "supported-unverified" or install_probe.get("offlineSourceIlCliCandidateFound"):
        source_status = "supported-unverified"
        source_reason = "Candidate Source/IL export surface detected; requires schema review and 3x offline re-export verification."
    else:
        source_status = "blocked"
        source_reason = (
            "No supported CLI or public NsightGraphicsSDK API found to export Source/IL CSV from archived "
            ".ngfx-gputrace; bounded --auto-export + --real-time-shader-profiler emitted metrics tables only."
        )

    return [
        {
            "stage": "collect",
            "capabilityId": "gpu_trace_collect_cli_sdk",
            "description": "Bounded GPU Trace collection via ngfx.exe + NGFX SDK start/stop with CaptureSymbols and --real-time-shader-profiler",
            "status": "verified" if collect_verified else "blocked",
            "noManualClick": no_click,
            "noNsightGuiProcess": no_gui,
            "noInteractiveDesktop": no_desktop,
        },
        {
            "stage": "export",
            "capabilityId": "gpu_trace_metrics_auto_export",
            "description": "GPU Trace metrics table export via ngfx.exe --auto-export (D3DPERF_EVENTS / GPUTRACE_REGIMES / REPRO_INFO / FRAME)",
            "status": "verified" if metrics_export_verified else "blocked",
            "noManualClick": no_click,
            "noNsightGuiProcess": no_gui,
            "noInteractiveDesktop": no_desktop,
        },
        {
            "stage": "export",
            "capabilityId": "source_il_csv_headless_export",
            "description": "Headless Source/IL per-line samples and stall CSV export for a selected shader and range",
            "status": source_status,
            "reason": source_reason,
            "noManualClick": False if source_status != "verified" else no_click,
            "noNsightGuiProcess": False if source_status != "verified" else no_gui,
            "noInteractiveDesktop": False if source_status != "verified" else no_desktop,
        },
        {
            "stage": "export",
            "capabilityId": "source_il_csv_ui_export",
            "description": "Interactive Nsight Graphics UI Shader Profiler Export CSV (historical M0/M1 path)",
            "status": "supported-unverified",
            "reason": "Depends on interactive desktop + Nsight GUI UI clicks; excluded from headless automation.",
            "noManualClick": False,
            "noNsightGuiProcess": False,
            "noInteractiveDesktop": False,
        },
        {
            "stage": "query",
            "capabilityId": "native_source_csv_parse",
            "description": "Offline Source/IL CSV normalization, hotspot ranking, and source-context query (Tools/Perf/NsightSource.py)",
            "status": "supported-unverified",
            "reason": "Offline stdlib parser verified on pinned fixtures by MetallicNsightSourceTests / MetallicNativeNsightSourceTests; independent of live export.",
            "noManualClick": True,
            "noNsightGuiProcess": True,
            "noInteractiveDesktop": True,
        },
    ]


def run_bounded_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run install probe + bounded Medium-integrity GPU Trace + process/window monitor + AC2 classifier."""
    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", None) else ROOT
    exe = Path(args.exe).resolve()
    output = ensure_external_output_dir(
        Path(args.output),
        repo_root=repo_root,
        allow_inside_repo=bool(args.allow_output_inside_repo),
    )
    if output.exists():
        raise ValueError(f"Use a fresh output directory (already exists): {output}")

    extra_args = list(args.ngfx_arg or ())
    for flag in extra_args:
        if any(pat.match(flag) for pat in DISABLING_SHADER_FLAG_PATTERNS):
            raise ValueError(
                f"Refusing shader/debug-disabling ngfx flag '{flag}'; Issue #67 AC1 requires retaining "
                "shader pipelines, bindings, and debug-info collection."
            )
    if "--real-time-shader-profiler" not in extra_args:
        extra_args.append("--real-time-shader-profiler")

    source_cases_path = Path(args.cases).resolve() if args.cases else DEFAULT_CASES_PATH
    source_config = load_json(source_cases_path)
    spec = next((c for c in source_config["cases"] if c["id"] == args.case_id), None)
    if spec is None:
        raise ValueError(f"Case ID {args.case_id!r} not found in {source_cases_path}")

    frames = int(args.frames)
    warmup = int(args.warmup_frames)
    timing = int(args.timing_frames)
    trace_frame = int(args.trace_frame)
    if not (0 < trace_frame < warmup and timing >= 1 and frames > warmup + timing):
        raise ValueError(
            f"Invalid bounded frame window: require 0 < trace_frame ({trace_frame}) < warmup ({warmup}), "
            f"timing ({timing}) >= 1, frames ({frames}) > warmup + timing"
        )

    output.mkdir(parents=True, exist_ok=False)

    # Step 1: Probe Nsight CLI help outputs and NsightGraphicsSDK headers.
    install_probe = probe_nsight_installation(
        output_dir=output / "install-probe",
        ngfx_path=args.ngfx,
        nsight_root=args.nsight_root,
    )

    # Step 2: Materialize minimal single-case bounded workload config with CaptureSymbols enabled.
    trace_fixtures = output / "fixtures"
    trace_fixtures.mkdir()
    src_graph = source_cases_path.parent / spec["graph"]
    dst_graph = trace_fixtures / spec["graph"]
    dst_graph.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_graph, dst_graph)

    bounded_spec = dict(spec)
    bounded_spec.pop("frameCount", None)
    bounded_spec.pop("captureFrames", None)
    trace_config = {
        **source_config,
        "frames": frames,
        "warmupFrames": warmup,
        "timingFrames": timing,
        "cases": [bounded_spec],
        "nsightTraceFrame": trace_frame,
    }
    trace_cases_path = trace_fixtures / "Cases.json"
    save_json(trace_cases_path, trace_config)

    app_dir = output / "app"
    app_dir.mkdir()
    capture_root = output / "nsight"

    app_dir_arg = f'"{app_dir}"' if " " in str(app_dir) else str(app_dir)
    target_args = (
        f"--gtest_filter=*material_phase0_baseline* --rhi-no-validation "
        f"--rhi-no-html-report --output-dir {app_dir_arg}"
    )

    session_info = query_desktop_session_info()
    monitor = ProcessAndWindowMonitor(
        nsight_install_root=Path(install_probe["installRoot"]),
        target_exe=exe,
        poll_interval_seconds=0.1,
    )
    monitor.start()
    capture_result: dict[str, Any] | None = None
    capture_error: str | None = None
    try:
        capture_result = _STAGING.execute_capture(
            source_exe=exe,
            output_dir=capture_root,
            activity="GPU Trace Profiler",
            workload_profile="rhi-test",
            ngfx_path=args.ngfx,
            nsight_root=args.nsight_root,
            stage=not args.no_stage,
            working_dir=repo_root,
            repo_root=repo_root,
            target_args=target_args,
            env_overrides={
                "METALLIC_MATERIAL_BASELINE_CASES": str(trace_cases_path),
                "METALLIC_VK_PIPELINE_STATISTICS": "0",
                "METALLIC_NSIGHT_GRAPHICS_CAPTURE": "0",
                "METALLIC_SHADER_CAPTURE_SYMBOLS": "1",
            },
            architecture=args.architecture,
            metric_set_name=args.metric_set_name,
            start_with_ngfx_sdk=True,
            stop_with_ngfx_sdk=True,
            max_duration_ms=args.max_duration_ms,
            set_gpu_clocks=args.clocks,
            auto_export=True,
            trace_timeout=args.trace_timeout,
            extra_ngfx_args=extra_args,
            timeout_seconds=float(args.timeout),
        )
    except Exception as exc:
        capture_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        job_procs = (
            capture_result["manifest"].get("observedProcesses", [])
            if capture_result and "manifest" in capture_result
            else []
        )
        inventory = monitor.stop(job_observed_processes=job_procs)
        save_json(output / "ProcessAndWindowInventory.json", {
            "session": session_info,
            "captureError": capture_error,
            **inventory,
        })

    manifest = capture_result["manifest"]
    baseline_report_path = app_dir / "MaterialBaseline.json"
    if not baseline_report_path.is_file():
        raise ValueError(f"Missing MaterialBaseline.json from bounded GPU Trace run: {baseline_report_path}")
    baseline_report = load_json(baseline_report_path)
    if (
        baseline_report.get("status") != "passed"
        or baseline_report.get("validation")
        or baseline_report.get("shaderDebugMode") != "capture"
        or baseline_report.get("shaderOptimization") != "O1"
    ):
        raise ValueError(
            f"Bounded GPU Trace workload receipt invalid: status={baseline_report.get('status')}, "
            f"shaderDebugMode={baseline_report.get('shaderDebugMode')}, "
            f"shaderOptimization={baseline_report.get('shaderOptimization')}"
        )
    sdk_trace = baseline_report["cases"][0].get("sdkTrace", {})
    if not sdk_trace.get("complete") or sdk_trace.get("frame") != trace_frame or sdk_trace.get("frames") != 1:
        raise ValueError(f"Incomplete sdkTrace receipt in MaterialBaseline.json: {sdk_trace}")

    # Hash stdout/stderr logs as well as capture artifacts so every AC1 artifact has SHA-256 provenance.
    stdout_log = Path(manifest["artifacts"]["stdoutLog"])
    stderr_log = Path(manifest["artifacts"]["stderrLog"])
    log_artifacts = {
        "stdoutLog": {"path": str(stdout_log), "sizeBytes": stdout_log.stat().st_size, "sha256": sha256_file(stdout_log)},
        "stderrLog": {"path": str(stderr_log), "sizeBytes": stderr_log.stat().st_size, "sha256": sha256_file(stderr_log)},
        "materialBaselineReport": {
            "path": str(baseline_report_path),
            "sizeBytes": baseline_report_path.stat().st_size,
            "sha256": sha256_file(baseline_report_path),
        },
        "captureManifest": {
            "path": str(capture_result["manifestPath"]),
            "sizeBytes": Path(capture_result["manifestPath"]).stat().st_size,
            "sha256": sha256_file(Path(capture_result["manifestPath"])),
        },
    }

    gpu_devices = manifest.get("gpu", {}).get("devices", [])
    gpu_name = gpu_devices[0]["name"] if gpu_devices else None
    driver_version = manifest.get("gpu", {}).get("driverVersion")
    nsight_version = manifest.get("nsight", {}).get("ngfxVersion")
    sdk_versions = [v["version"] for v in install_probe["sdkScan"].get("versions", [])]
    ngfx_command = manifest.get("workload", {}).get("command", [])

    export_classification = classify_exports_directory(
        capture_root / "capture",
        nsight_version=nsight_version,
        driver_version=driver_version,
        gpu_name=gpu_name,
        sdk_versions=sdk_versions,
        ngfx_command=ngfx_command,
        offline_cli_candidate_found=install_probe["offlineSourceIlCliCandidateFound"],
    )

    headless_props = evaluate_headless_properties(
        capture_succeeded=True,
        inventory=inventory,
        session_info=session_info,
    )

    capability_matrix = build_three_stage_capability_matrix(
        collect_verified=bool(export_classification["traceArchiveCount"] >= 1 and sdk_trace.get("complete")),
        metrics_export_verified=export_classification["metricsTableCount"] >= 1,
        headless_properties=headless_props,
        export_classification=export_classification,
        install_probe=install_probe,
        offline_reexport_verified=False,
    )

    audit_report = {
        "protocol": AUDIT_PROTOCOL,
        "timestampUtc": utc_now_iso(),
        "outputDirectory": str(output),
        "gitCommit": manifest.get("gitCommit"),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "gpu": manifest.get("gpu"),
            "nsight": manifest.get("nsight"),
            "sdkVersions": sdk_versions,
            "session": session_info,
            "hostIntegrity": manifest.get("host"),
        },
        "workload": {
            "caseId": args.case_id,
            "frames": frames,
            "warmupFrames": warmup,
            "timingFrames": timing,
            "traceFrame": trace_frame,
            "shaderDebugMode": baseline_report.get("shaderDebugMode"),
            "shaderOptimization": baseline_report.get("shaderOptimization"),
            "sdkTrace": sdk_trace,
            "architecture": args.architecture,
            "metricSetName": args.metric_set_name,
            "clockPolicy": args.clocks,
            "maxDurationMs": args.max_duration_ms,
            "traceTimeoutSeconds": args.trace_timeout,
            "ngfxCommand": ngfx_command,
            "exitCode": manifest.get("workload", {}).get("exitCode"),
            "durationSeconds": manifest.get("workload", {}).get("durationSeconds"),
            "staged": not args.no_stage,
        },
        "installProbeSummary": {
            "installRoot": install_probe["installRoot"],
            "unknownNgfxCliExecutables": install_probe["unknownNgfxCliExecutables"],
            "offlineSourceIlCliCandidateFound": install_probe["offlineSourceIlCliCandidateFound"],
            "cliProbes": [
                {
                    "executable": p["executable"],
                    "exitCode": p["exitCode"],
                    "helpOutputReceived": p["helpOutputReceived"],
                    "hasAutoExport": p["parsed"]["hasAutoExport"],
                    "hasRealTimeShaderProfiler": p["parsed"]["hasRealTimeShaderProfiler"],
                    "candidateOfflineSourceExportFlags": p["parsed"]["candidateOfflineSourceExportFlags"],
                    "helpLogPath": p["helpLogPath"],
                    "helpLogSha256": p["helpLogSha256"],
                }
                for p in install_probe["cliProbes"]
            ],
            "sdkVersions": sdk_versions,
            "sdkOfflineSourceIlApiFound": install_probe["sdkScan"]["offlineSourceIlApiFound"],
        },
        "logsAndReceipts": log_artifacts,
        "processAndWindowInventory": inventory,
        "headlessProperties": headless_props,
        "exportClassification": export_classification,
        "capabilityMatrix": capability_matrix,
    }
    save_json(output / "AuditReport.json", audit_report)
    print(json.dumps(audit_report, indent=2, ensure_ascii=False))
    return audit_report


# ---------------------------------------------------------------------------
# Experiment 4 (AC3 positive branch): 3x offline re-export verification
# ---------------------------------------------------------------------------

def verify_offline_reexport(
    *,
    trace_path: Path,
    command_template: Sequence[str],
    output_dir: Path,
    nsight_version: str,
    selection: dict[str, Any],
    repeats: int = 3,
    nsight_install_root: Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    process_snapshot_fn: Callable[[], dict[int, dict[str, Any]]] | None = None,
    window_snapshot_fn: Callable[[dict[int, dict[str, Any]] | None], dict[tuple[int, int], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Re-export an archived .ngfx-gputrace N times without Nsight GUI and verify consistency + error exit."""
    if repeats < 3:
        raise ValueError("AC3 offline re-export requires at least 3 repeats")
    trace_path = Path(trace_path).resolve()
    if not trace_path.is_file() or trace_path.stat().st_size == 0:
        raise FileNotFoundError(f"Archived trace file missing or empty: {trace_path}")
    trace_sha = sha256_file(trace_path)

    out_root = Path(output_dir).resolve()
    if out_root.exists():
        raise ValueError(f"Use a fresh output directory: {out_root}")
    out_root.mkdir(parents=True, exist_ok=False)

    proc_snap = process_snapshot_fn or snapshot_running_processes
    pre_procs = proc_snap()
    active_gui = [
        rec for rec in pre_procs.values()
        if is_nsight_gui_process(rec.get("exeName"), rec.get("imagePath"), nsight_install_root=nsight_install_root)
    ]
    if active_gui:
        raise RuntimeError(
            f"Nsight GUI process is running before offline re-export (close Nsight UI first): {active_gui}"
        )

    bundles: list[dict[str, Any]] = []
    repeat_records: list[dict[str, Any]] = []

    for index in range(1, repeats + 1):
        if sha256_file(trace_path) != trace_sha:
            raise RuntimeError("Archived .ngfx-gputrace SHA-256 changed between repeats")
        rep_dir = out_root / f"repeat-{index}"
        export_dir = rep_dir / "export"
        export_dir.mkdir(parents=True)
        cmd = [
            token.replace("{trace}", str(trace_path)).replace("{out_dir}", str(export_dir))
            for token in command_template
        ]
        monitor = ProcessAndWindowMonitor(
            nsight_install_root=nsight_install_root,
            poll_interval_seconds=0.05,
            process_snapshot_fn=process_snapshot_fn,
            window_snapshot_fn=window_snapshot_fn,
        )
        monitor.start()
        try:
            completed = runner(cmd, capture_output=True, text=True, timeout=180, check=False)
        finally:
            inventory = monitor.stop()

        if inventory["nsightGuiProcesses"] or inventory["nsightVisibleWindows"]:
            raise RuntimeError(f"Repeat {index} spawned Nsight GUI process/window during offline re-export")
        if completed.returncode != 0:
            raise RuntimeError(
                f"Repeat {index} offline re-export failed (exit {completed.returncode}): {completed.stderr}"
            )

        classified = classify_exports_directory(export_dir)
        native_files = [e for e in classified["exportedFiles"] if e["classification"] == "nsight-source-il-csv"]
        if len(native_files) != 1:
            raise ValueError(
                f"Repeat {index} expected exactly 1 native Source/IL CSV, found {len(native_files)}"
            )
        csv_path = export_dir / native_files[0]["relativePath"]
        context_path = rep_dir / "context.json"
        save_json(context_path, {
            "artifact_sha256": trace_sha,
            "nsight_version": nsight_version,
            "export_id": f"offline-repeat-{index}",
            "selection": selection,
        })
        bundle_dir = rep_dir / "bundle"
        _NSIGHT_SOURCE.import_bundle(csv_path, None, context_path, bundle_dir, native=True)
        loaded = _NSIGHT_SOURCE.load_bundle(bundle_dir)
        bundles.append(loaded)
        repeat_records.append({
            "repeat": index,
            "command": cmd,
            "exitCode": int(completed.returncode),
            "csvPath": str(csv_path),
            "csvSha256": native_files[0]["sha256"],
            "shaders": _NSIGHT_SOURCE.shaders(loaded),
            "nsightGuiProcessCount": len(inventory["nsightGuiProcesses"]),
        })

    comparison = _NSIGHT_SOURCE.compare_repeats(bundles)
    if not comparison.get("structured_results_equal"):
        raise ValueError("3x offline re-export produced non-identical structured results")

    # Negative test: verify non-zero error exit when given a missing trace path.
    missing_trace = out_root / "nonexistent-trace.ngfx-gputrace"
    bad_dir = out_root / "negative-error-check"
    bad_dir.mkdir()
    bad_cmd = [
        token.replace("{trace}", str(missing_trace)).replace("{out_dir}", str(bad_dir))
        for token in command_template
    ]
    bad_completed = runner(bad_cmd, capture_output=True, text=True, timeout=60, check=False)
    if bad_completed.returncode == 0:
        raise ValueError("Offline re-export tool returned exit code 0 for a nonexistent trace path")

    report = {
        "protocol": REEXPORT_PROTOCOL,
        "timestampUtc": utc_now_iso(),
        "tracePath": str(trace_path),
        "traceSha256": trace_sha,
        "repeats": repeat_records,
        "comparison": comparison,
        "negativeErrorExitCheck": {
            "command": bad_cmd,
            "exitCode": int(bad_completed.returncode),
            "nonZeroVerified": bad_completed.returncode != 0,
        },
        "verified": True,
    }
    save_json(out_root / "OfflineReexportReport.json", report)
    return report


# ---------------------------------------------------------------------------
# AC4 helper: validate metallicctl perf capabilities JSON contract
# ---------------------------------------------------------------------------

def validate_perf_capabilities_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify metallicctl perf capabilities marks live Nsight Source/IL export as blocked with reasons."""
    result = payload.get("result", payload)
    if result.get("schemaVersion") != 1:
        raise ValueError(f"Expected perf.capabilities schemaVersion 1, got {result.get('schemaVersion')!r}")
    caps = result.get("capabilities")
    if not isinstance(caps, dict):
        raise ValueError("Missing capabilities object in perf.capabilities response")

    required_blocked = (
        "graphics_capture",
        "gpu_trace_metrics_export",
        "shader_summary_export",
        "source_hotspots",
        "dependencies",
        "full_disassembly",
    )
    errors: list[str] = []
    checked: dict[str, Any] = {}
    for cap_id in required_blocked:
        row = caps.get(cap_id)
        if not isinstance(row, dict):
            errors.append(f"Missing capability row: {cap_id}")
            continue
        checked[cap_id] = {
            "status": row.get("status"),
            "provider": row.get("provider"),
            "tool": row.get("tool"),
            "reason": row.get("reason"),
        }
        if row.get("status") != "blocked":
            errors.append(f"{cap_id} expected status='blocked', got {row.get('status')!r}")
        if not row.get("reason"):
            errors.append(f"{cap_id} is missing a non-empty reason")
        if row.get("tool") != "NVIDIA Nsight Graphics":
            errors.append(f"{cap_id} expected tool='NVIDIA Nsight Graphics', got {row.get('tool')!r}")

    parser_row = caps.get("native_source_csv_parse")
    if not isinstance(parser_row, dict):
        errors.append("Missing capability row: native_source_csv_parse")
    else:
        checked["native_source_csv_parse"] = {
            "status": parser_row.get("status"),
            "provider": parser_row.get("provider"),
            "repositoryScript": parser_row.get("repositoryScript"),
            "reason": parser_row.get("reason"),
        }
        if parser_row.get("status") != "supported-unverified":
            errors.append(
                f"native_source_csv_parse expected status='supported-unverified', got {parser_row.get('status')!r}"
            )
        if parser_row.get("repositoryScript") != "Tools/Perf/NsightSource.py":
            errors.append(
                f"native_source_csv_parse expected repositoryScript='Tools/Perf/NsightSource.py', "
                f"got {parser_row.get('repositoryScript')!r}"
            )

    if errors:
        raise ValueError("; ".join(errors))
    return {"verified": True, "schemaVersion": 1, "scope": result.get("scope"), "checked": checked}


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    probe = sub.add_parser("probe-install", help="Probe installed Nsight CLI --help outputs and SDK headers")
    probe.add_argument("--output", type=Path, default=None, help="Optional external directory to save help dumps and InstallProbe.json")
    probe.add_argument("--ngfx", type=Path, default=None)
    probe.add_argument("--nsight-root", type=Path, default=None)
    probe.add_argument("--allow-output-inside-repo", action="store_true")

    run_cmd = sub.add_parser("run", help="Run bounded GPU Trace + --auto-export + --real-time-shader-profiler audit")
    run_cmd.add_argument("--exe", type=Path, required=True, help="Path to built MetallicRHITestsMaterial.exe")
    run_cmd.add_argument("--output", type=Path, required=True, help="Fresh external evidence directory (outside repo)")
    run_cmd.add_argument("--case-id", default="OpenPBRDeferred", help="Case ID in Cases.json (default: OpenPBRDeferred)")
    run_cmd.add_argument("--cases", type=Path, default=None, help="Cases.json path (default: LookDev/MaterialSystem/Cases.json)")
    run_cmd.add_argument("--frames", type=int, default=16)
    run_cmd.add_argument("--warmup-frames", type=int, default=10)
    run_cmd.add_argument("--timing-frames", type=int, default=4)
    run_cmd.add_argument("--trace-frame", type=int, default=8)
    run_cmd.add_argument("--architecture", default="Blackwell GB20x")
    run_cmd.add_argument("--metric-set-name", default="Top-Level Triage")
    run_cmd.add_argument("--clocks", choices=("unaltered", "base"), default="unaltered")
    run_cmd.add_argument("--max-duration-ms", type=int, default=5000)
    run_cmd.add_argument("--trace-timeout", type=int, default=180)
    run_cmd.add_argument("--timeout", type=int, default=360)
    run_cmd.add_argument("--ngfx", type=Path, default=None)
    run_cmd.add_argument("--nsight-root", type=Path, default=None)
    run_cmd.add_argument("--no-stage", action="store_true")
    run_cmd.add_argument("--ngfx-arg", action="append", default=[])
    run_cmd.add_argument("--repo-root", type=Path, default=None, help="Repository root for working_dir and repo-containment guard")
    run_cmd.add_argument("--allow-output-inside-repo", action="store_true")

    classify = sub.add_parser("classify-exports", help="Classify an existing GPU Trace capture/export directory")
    classify.add_argument("directory", type=Path)
    classify.add_argument("--nsight-version", default=None)
    classify.add_argument("--driver-version", default=None)
    classify.add_argument("--gpu-name", default=None)

    reexport = sub.add_parser("verify-offline-reexport", help="Verify 3x offline re-export from an archived .ngfx-gputrace")
    reexport.add_argument("--trace", type=Path, required=True)
    reexport.add_argument("--command-json", required=True, help="JSON argv array template using {trace} and {out_dir}")
    reexport.add_argument("--output", type=Path, required=True)
    reexport.add_argument("--nsight-version", required=True)
    reexport.add_argument("--selection-json", required=True, help="JSON selection object (id, requested_scope, achieved_scope)")
    reexport.add_argument("--repeats", type=int, default=3)
    reexport.add_argument("--nsight-root", type=Path, default=None)
    reexport.add_argument("--allow-output-inside-repo", action="store_true")

    caps = sub.add_parser("check-perf-capabilities", help="Validate metallicctl perf capabilities JSON output")
    caps.add_argument("--json-file", type=Path, default=None, help="JSON file (reads stdin if omitted)")

    args = parser.parse_args(argv)
    if args.action == "probe-install":
        out = (
            ensure_external_output_dir(args.output, repo_root=ROOT, allow_inside_repo=bool(args.allow_output_inside_repo))
            if args.output
            else None
        )
        result = probe_nsight_installation(output_dir=out, ngfx_path=args.ngfx, nsight_root=args.nsight_root)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.action == "run":
        run_bounded_audit(args)
        return 0
    if args.action == "classify-exports":
        result = classify_exports_directory(
            args.directory,
            nsight_version=args.nsight_version,
            driver_version=args.driver_version,
            gpu_name=args.gpu_name,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.action == "verify-offline-reexport":
        out = ensure_external_output_dir(args.output, repo_root=ROOT, allow_inside_repo=bool(args.allow_output_inside_repo))
        result = verify_offline_reexport(
            trace_path=args.trace,
            command_template=json.loads(args.command_json),
            output_dir=out,
            nsight_version=args.nsight_version,
            selection=json.loads(args.selection_json),
            repeats=args.repeats,
            nsight_install_root=args.nsight_root,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.action == "check-perf-capabilities":
        payload = load_json(args.json_file) if args.json_file else json.loads(sys.stdin.read())
        result = validate_perf_capabilities_payload(payload)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
