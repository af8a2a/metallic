"""Windows Mandatory Integrity Control pre-capture probe, staging, capture, and replay verification for Nsight Graphics.

Windows creates a child process at the lower of the launching user's token
integrity level and the target executable file's mandatory integrity label.
When a built executable inherits a Low mandatory label, ngfx.exe can run at
Medium while the Nsight-launched Metallic child process runs at Low, causing
HTML report writes and PROJECT_SOURCE_DIR/.cache/scene-streams writes to fail
and producing deceptive UI-only captures.

This tool enforces a fail-closed workflow:
  - stage:   Byte-copy target EXE and sibling DLLs into a fresh Medium-integrity
             directory without inheriting Low security descriptors, verifying
             SHA-256 hashes and file mandatory integrity labels.
  - probe:   Inspect host integrity, target file label, and the actual child
             process TokenIntegrityLevel launched by ngfx.exe (or directly),
             aborting immediately on Low integrity.
  - capture: Run pre-capture integrity & staging verification, execute Nsight
             capture under a Win32 Job Object + I/O Completion Port child
             process monitor, verify post-capture hashes, HTML report,
             .cache/scene-streams source-identity write, and non-UI-only
             workload evidence, and write CaptureManifest.json.
  - replay:  Verify a CaptureManifest.json artifact SHA-256 and execute
             ngfx-replay --present-hidden --loop-count 3, requiring exit 0.
  - verify:  Validate an existing CaptureManifest.json offline.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

if os.name == "nt":
    import ctypes.wintypes as wintypes

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "metallic-nsight-capture-integrity-v1"
STAGING_PROTOCOL = "metallic-nsight-runtime-staging-v1"

SECURITY_MANDATORY_UNTRUSTED_RID = 0x0000
SECURITY_MANDATORY_LOW_RID = 0x1000
SECURITY_MANDATORY_MEDIUM_RID = 0x2000
SECURITY_MANDATORY_MEDIUM_PLUS_RID = 0x2100
SECURITY_MANDATORY_HIGH_RID = 0x3000
SECURITY_MANDATORY_SYSTEM_RID = 0x4000
SECURITY_MANDATORY_PROTECTED_PROCESS_RID = 0x5000

INTEGRITY_LEVEL_NAMES = {
    SECURITY_MANDATORY_UNTRUSTED_RID: "Untrusted",
    SECURITY_MANDATORY_LOW_RID: "Low",
    SECURITY_MANDATORY_MEDIUM_RID: "Medium",
    SECURITY_MANDATORY_MEDIUM_PLUS_RID: "MediumPlus",
    SECURITY_MANDATORY_HIGH_RID: "High",
    SECURITY_MANDATORY_SYSTEM_RID: "System",
    SECURITY_MANDATORY_PROTECTED_PROCESS_RID: "ProtectedProcess",
}

EXIT_LOW_INTEGRITY = 2

DEFAULT_NSIGHT_INSTALL_PARENT = Path(r"C:\Program Files\NVIDIA Corporation")
NSIGHT_HOST_SUBPATH = Path("host") / "windows-desktop-nomad-x64"
ZERO_TEST_FILTER = "__MetallicIntegrityProbeNoMatch__"
VERSION_LINE_RE = re.compile(r"^Version(?:\s*:|\s+)\d+\.\d+", re.IGNORECASE)
CAPTURE_SAVED_RE = re.compile(
    r"Capture saved to:\s*(?:\r?\n\s*)?([^\r\n]+\.ngfx-capture)",
    re.IGNORECASE,
)

FAILURE_LOG_PATTERNS = (
    ("scene-stream-source-identity-write-failed", re.compile(r"Cannot write scene streaming source identity", re.IGNORECASE)),
    ("scene-stream-cache-dir-failed", re.compile(r"Cannot create scene streaming cache", re.IGNORECASE)),
    ("scene-stream-cook-failed", re.compile(r"Cannot cook scene streaming geometry", re.IGNORECASE)),
    ("html-report-write-failed", re.compile(r"HTML report failed", re.IGNORECASE)),
    ("invalid-viewport-preview", re.compile(r"Smoke test did not produce a valid viewport preview", re.IGNORECASE)),
    ("nsight-low-integrity-guard", re.compile(r"TokenIntegrityLevel is below Medium", re.IGNORECASE)),
    ("nsight-startup-failed", re.compile(r"Nsight startup failed", re.IGNORECASE)),
)

# Helper binaries deployed alongside Metallic.exe / LookDev.exe that may be spawned
# during Nsight Graphics Capture + replay collection.
AUTO_HELPER_EXES = {
    "metallic.exe": ("MetallicNsightReplay.exe",),
    "lookdev.exe": ("MetallicNsightReplay.exe",),
}


class IntegrityError(RuntimeError):
    """Base error for Windows Mandatory Integrity Control violations."""


class LowIntegrityError(IntegrityError):
    """Raised when a host, staged file, or Nsight-launched child is below Medium integrity."""


class StagingHashMismatchError(IntegrityError):
    """Raised when staged runtime files do not match the current build SHA-256."""


class CaptureValidationError(RuntimeError):
    """Raised when capture artifacts, workload checks, or replay verification fail."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def integrity_level_name(rid: int | None) -> str:
    if rid is None:
        return "Unknown"
    if rid in INTEGRITY_LEVEL_NAMES:
        return INTEGRITY_LEVEL_NAMES[rid]
    if rid < SECURITY_MANDATORY_LOW_RID:
        return f"Untrusted(0x{rid:x})"
    if rid < SECURITY_MANDATORY_MEDIUM_RID:
        return f"Low(0x{rid:x})"
    if rid < SECURITY_MANDATORY_HIGH_RID:
        return f"Medium(0x{rid:x})"
    if rid < SECURITY_MANDATORY_SYSTEM_RID:
        return f"High(0x{rid:x})"
    return f"System(0x{rid:x})"


def is_medium_or_higher(rid: int) -> bool:
    return rid >= SECURITY_MANDATORY_MEDIUM_RID


def make_integrity_record(rid: int) -> dict[str, Any]:
    return {
        "rid": int(rid),
        "level": integrity_level_name(rid),
        "sid": f"S-1-16-{int(rid)}",
        "mediumOrHigher": is_medium_or_higher(int(rid)),
    }


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path: Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def normalize_win_path(path: str | Path) -> str:
    try:
        resolved = Path(path).resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(os.path.normpath(str(resolved)))


def paths_refer_to_same_file(lhs: str | Path | None, rhs: str | Path | None) -> bool:
    if not lhs or not rhs:
        return False
    lhs_path = Path(lhs)
    rhs_path = Path(rhs)
    try:
        if lhs_path.exists() and rhs_path.exists():
            return os.path.samefile(lhs_path, rhs_path)
    except OSError:
        pass
    return normalize_win_path(lhs_path) == normalize_win_path(rhs_path)


# ---------------------------------------------------------------------------
# Win32 Mandatory Integrity Control & Job Object / IOCP monitoring primitives
# ---------------------------------------------------------------------------

if os.name == "nt":
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ADVAPI32 = ctypes.WinDLL("advapi32", use_last_error=True)

    _TOKEN_QUERY = 0x0008
    _TOKEN_INTEGRITY_LEVEL = 25
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _LABEL_SECURITY_INFORMATION = 0x00000010
    _SE_FILE_OBJECT = 1
    _ACL_SIZE_INFORMATION_CLASS = 2
    _SYSTEM_MANDATORY_LABEL_ACE_TYPE = 0x11

    _CREATE_SUSPENDED = 0x00000004
    _CREATE_UNICODE_ENVIRONMENT = 0x00000400
    _CREATE_NO_WINDOW = 0x08000000
    _STARTF_USESTDHANDLES = 0x00000100
    _STARTF_USESHOWWINDOW = 0x00000001
    _SW_HIDE = 0

    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _FILE_SHARE_READ = 0x00000001
    _FILE_SHARE_WRITE = 0x00000002
    _CREATE_ALWAYS = 2
    _OPEN_EXISTING = 3
    _FILE_ATTRIBUTE_NORMAL = 0x00000080
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    _JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
    _JOB_OBJECT_ASSOCIATE_COMPLETION_PORT_INFO = 7
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO = 4
    _JOB_OBJECT_MSG_NEW_PROCESS = 6
    _JOB_OBJECT_MSG_EXIT_PROCESS = 7
    _JOB_OBJECT_MSG_ABNORMAL_EXIT_PROCESS = 8
    _WAIT_OBJECT_0 = 0
    _WAIT_TIMEOUT = 0x00000102
    _ERROR_WAIT_TIMEOUT = 258
    _ERROR_MORE_DATA = 234

    class _SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

    class _ACL_SIZE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("AceCount", wintypes.DWORD),
            ("AclBytesInUse", wintypes.DWORD),
            ("AclBytesFree", wintypes.DWORD),
        ]

    class _ACE_HEADER(ctypes.Structure):
        _fields_ = [
            ("AceType", ctypes.c_ubyte),
            ("AceFlags", ctypes.c_ubyte),
            ("AceSize", wintypes.WORD),
        ]

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(ctypes.c_ubyte)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_ASSOCIATE_COMPLETION_PORT(ctypes.Structure):
        _fields_ = [
            ("CompletionKey", ctypes.c_void_p),
            ("CompletionPort", wintypes.HANDLE),
        ]

    _KERNEL32.GetCurrentProcess.argtypes = []
    _KERNEL32.GetCurrentProcess.restype = wintypes.HANDLE
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
    _KERNEL32.LocalFree.argtypes = [ctypes.c_void_p]
    _KERNEL32.LocalFree.restype = ctypes.c_void_p
    _KERNEL32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _KERNEL32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _KERNEL32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _KERNEL32.CreateFileW.restype = wintypes.HANDLE
    _KERNEL32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.POINTER(_STARTUPINFOW),
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    _KERNEL32.CreateProcessW.restype = wintypes.BOOL
    _KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.CreateIoCompletionPort.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    _KERNEL32.CreateIoCompletionPort.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _KERNEL32.QueryInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    _KERNEL32.ResumeThread.argtypes = [wintypes.HANDLE]
    _KERNEL32.ResumeThread.restype = wintypes.DWORD
    _KERNEL32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateJobObject.restype = wintypes.BOOL
    _KERNEL32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateProcess.restype = wintypes.BOOL
    _KERNEL32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _KERNEL32.WaitForSingleObject.restype = wintypes.DWORD
    _KERNEL32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _KERNEL32.GetExitCodeProcess.restype = wintypes.BOOL
    _KERNEL32.GetQueuedCompletionStatus.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        wintypes.DWORD,
    ]
    _KERNEL32.GetQueuedCompletionStatus.restype = wintypes.BOOL

    _ADVAPI32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    _ADVAPI32.OpenProcessToken.restype = wintypes.BOOL
    _ADVAPI32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _ADVAPI32.GetTokenInformation.restype = wintypes.BOOL
    _ADVAPI32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
    _ADVAPI32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    _ADVAPI32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _ADVAPI32.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
    _ADVAPI32.IsValidSid.argtypes = [ctypes.c_void_p]
    _ADVAPI32.IsValidSid.restype = wintypes.BOOL
    _ADVAPI32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _ADVAPI32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    _ADVAPI32.GetAclInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    _ADVAPI32.GetAclInformation.restype = wintypes.BOOL
    _ADVAPI32.GetAce.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _ADVAPI32.GetAce.restype = wintypes.BOOL


def _require_windows() -> None:
    if os.name != "nt":
        raise RuntimeError("Windows Mandatory Integrity Control APIs require Windows")


def _rid_from_sid(sid_ptr: ctypes.c_void_p) -> int:
    if not sid_ptr or not _ADVAPI32.IsValidSid(sid_ptr):
        raise IntegrityError("TokenIntegrityLevel returned an invalid SID")
    count = int(_ADVAPI32.GetSidSubAuthorityCount(sid_ptr)[0])
    if count == 0:
        raise IntegrityError("TokenIntegrityLevel SID has zero sub-authorities")
    return int(_ADVAPI32.GetSidSubAuthority(sid_ptr, count - 1)[0])


def _query_token_integrity_from_process_handle(process_handle: int) -> dict[str, Any]:
    token = wintypes.HANDLE()
    if not _ADVAPI32.OpenProcessToken(process_handle, _TOKEN_QUERY, ctypes.byref(token)):
        err = ctypes.get_last_error()
        raise OSError(err, f"OpenProcessToken failed with Win32 error {err}")
    try:
        required_size = wintypes.DWORD(0)
        _ADVAPI32.GetTokenInformation(
            token, _TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(required_size)
        )
        if required_size.value == 0:
            err = ctypes.get_last_error()
            raise OSError(err, f"GetTokenInformation(TokenIntegrityLevel) size query failed ({err})")
        buffer = ctypes.create_string_buffer(required_size.value)
        if not _ADVAPI32.GetTokenInformation(
            token,
            _TOKEN_INTEGRITY_LEVEL,
            buffer,
            required_size.value,
            ctypes.byref(required_size),
        ):
            err = ctypes.get_last_error()
            raise OSError(err, f"GetTokenInformation(TokenIntegrityLevel) failed ({err})")
        label = _SID_AND_ATTRIBUTES.from_buffer(buffer)
        rid = _rid_from_sid(ctypes.c_void_p(label.Sid))
        return make_integrity_record(rid)
    finally:
        _KERNEL32.CloseHandle(token)


def _query_image_path_from_handle(process_handle: int) -> str | None:
    buffer = ctypes.create_unicode_buffer(32768)
    size = wintypes.DWORD(len(buffer))
    if not _KERNEL32.QueryFullProcessImageNameW(process_handle, 0, buffer, ctypes.byref(size)):
        return None
    raw_path = buffer.value
    try:
        return str(Path(raw_path).resolve(strict=False))
    except OSError:
        return raw_path


def query_process_integrity(pid: int | None = None) -> dict[str, Any]:
    """Query a Windows process's TokenIntegrityLevel via GetTokenInformation."""
    _require_windows()
    if pid is None or pid == os.getpid():
        handle = _KERNEL32.GetCurrentProcess()
        integrity = _query_token_integrity_from_process_handle(handle)
        return {
            "pid": os.getpid(),
            "imagePath": _query_image_path_from_handle(handle) or str(Path(sys.executable).resolve()),
            "tokenIntegrity": integrity,
        }

    handle = _KERNEL32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        err = ctypes.get_last_error()
        raise OSError(err, f"OpenProcess(pid={pid}) failed with Win32 error {err}")
    try:
        image_path = _query_image_path_from_handle(handle)
        integrity = _query_token_integrity_from_process_handle(handle)
        return {
            "pid": int(pid),
            "imagePath": image_path,
            "tokenIntegrity": integrity,
        }
    finally:
        _KERNEL32.CloseHandle(handle)


def query_file_integrity_label(path: Path) -> dict[str, Any]:
    """Read a file or directory's NTFS mandatory integrity label (SACL LABEL_SECURITY_INFORMATION)."""
    _require_windows()
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    sacl = ctypes.c_void_p()
    security_descriptor = ctypes.c_void_p()
    rc = _ADVAPI32.GetNamedSecurityInfoW(
        str(target),
        _SE_FILE_OBJECT,
        _LABEL_SECURITY_INFORMATION,
        None,
        None,
        None,
        ctypes.byref(sacl),
        ctypes.byref(security_descriptor),
    )
    if rc != 0:
        raise OSError(rc, f"GetNamedSecurityInfoW(LABEL_SECURITY_INFORMATION) failed for {target} (Win32 {rc})")
    try:
        if sacl.value:
            info = _ACL_SIZE_INFORMATION()
            if not _ADVAPI32.GetAclInformation(
                sacl, ctypes.byref(info), ctypes.sizeof(info), _ACL_SIZE_INFORMATION_CLASS
            ):
                err = ctypes.get_last_error()
                raise OSError(err, f"GetAclInformation failed for {target} (Win32 {err})")
            for ace_index in range(info.AceCount):
                ace_ptr = ctypes.c_void_p()
                if not _ADVAPI32.GetAce(sacl, ace_index, ctypes.byref(ace_ptr)):
                    err = ctypes.get_last_error()
                    raise OSError(err, f"GetAce failed for {target} (Win32 {err})")
                header = _ACE_HEADER.from_address(ace_ptr.value)
                if header.AceType == _SYSTEM_MANDATORY_LABEL_ACE_TYPE:
                    # SYSTEM_MANDATORY_LABEL_ACE: ACE_HEADER (4 bytes) + ACCESS_MASK (4 bytes) + SID
                    sid_ptr = ctypes.c_void_p(ace_ptr.value + 8)
                    rid = _rid_from_sid(sid_ptr)
                    return {
                        "explicit": True,
                        "rid": rid,
                        "level": integrity_level_name(rid),
                        "sid": f"S-1-16-{rid}",
                        "effectiveRid": rid,
                        "effectiveLevel": integrity_level_name(rid),
                        "belowMedium": rid < SECURITY_MANDATORY_MEDIUM_RID,
                    }
        return {
            "explicit": False,
            "rid": None,
            "level": "ImplicitMedium",
            "sid": None,
            "effectiveRid": SECURITY_MANDATORY_MEDIUM_RID,
            "effectiveLevel": "Medium",
            "belowMedium": False,
        }
    finally:
        if security_descriptor.value:
            _KERNEL32.LocalFree(security_descriptor)


def _query_job_pids(job_handle: int) -> list[int]:
    capacity = 64
    while True:
        class _PID_LIST(ctypes.Structure):
            _fields_ = [
                ("NumberOfAssignedProcesses", wintypes.DWORD),
                ("NumberOfProcessIdsInList", wintypes.DWORD),
                ("ProcessIdList", ctypes.c_size_t * capacity),
            ]

        buf = _PID_LIST()
        ok = _KERNEL32.QueryInformationJobObject(
            job_handle,
            _JOB_OBJECT_BASIC_PROCESS_ID_LIST,
            ctypes.byref(buf),
            ctypes.sizeof(buf),
            None,
        )
        if ok:
            return [int(buf.ProcessIdList[i]) for i in range(buf.NumberOfProcessIdsInList)]
        err = ctypes.get_last_error()
        if err == _ERROR_MORE_DATA and capacity < 4096:
            capacity *= 2
            continue
        return []


def _encode_unicode_environment(env: dict[str, str] | None) -> ctypes.Array[ctypes.c_wchar] | None:
    if env is None:
        return None
    items = sorted(env.items(), key=lambda kv: kv[0].upper())
    block = "\0".join(f"{key}={value}" for key, value in items) + "\0\0"
    return ctypes.create_unicode_buffer(block, len(block))


def _create_inheritable_log_handle(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    sa = _SECURITY_ATTRIBUTES()
    sa.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
    sa.lpSecurityDescriptor = None
    sa.bInheritHandle = True
    handle = _KERNEL32.CreateFileW(
        str(path),
        _GENERIC_WRITE,
        _FILE_SHARE_READ | _FILE_SHARE_WRITE,
        ctypes.byref(sa),
        _CREATE_ALWAYS,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if not handle or handle == _INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise OSError(err, f"Cannot create log file '{path}' (Win32 {err})")
    return handle


def _create_inheritable_nul_handle() -> int:
    sa = _SECURITY_ATTRIBUTES()
    sa.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
    sa.lpSecurityDescriptor = None
    sa.bInheritHandle = True
    handle = _KERNEL32.CreateFileW(
        "NUL",
        _GENERIC_READ,
        _FILE_SHARE_READ | _FILE_SHARE_WRITE,
        ctypes.byref(sa),
        _OPEN_EXISTING,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if not handle or handle == _INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise OSError(err, f"Cannot open NUL input handle (Win32 {err})")
    return handle


def default_nsight_graphics_captures_dir() -> Path:
    return Path.home() / "Documents" / "NVIDIA Nsight Graphics" / "GraphicsCaptures"


def parse_capture_saved_paths(log_text: str) -> list[Path]:
    paths: list[Path] = []
    for match in CAPTURE_SAVED_RE.finditer(log_text):
        raw = match.group(1).strip().strip('"').strip("'")
        if raw:
            paths.append(Path(raw))
    return paths


def _cleanup_partial_capture_artifacts(
    capture_dir: Path | None,
    pre_existing: set[str],
    extra_dirs: Sequence[tuple[Path, set[str]]] = (),
    stdout_path: Path | None = None,
) -> list[str]:
    removed: list[str] = []
    seen_removed: set[str] = set()
    scan_targets: list[tuple[Path, set[str]]] = []
    if capture_dir is not None and capture_dir.is_dir():
        scan_targets.append((capture_dir, pre_existing))
    for extra_dir, extra_pre in extra_dirs:
        if extra_dir.is_dir():
            scan_targets.append((extra_dir, extra_pre))

    for directory, before in scan_targets:
        for item in sorted(directory.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(directory).as_posix()
            if rel in before:
                continue
            if item.suffix.lower() in (".ngfx-capture", ".ngfx-gputrace", ".ngfx-frame-debug"):
                norm = normalize_win_path(item)
                if norm in seen_removed:
                    continue
                try:
                    item.unlink()
                    removed.append(str(item))
                    seen_removed.add(norm)
                except OSError:
                    pass

    if stdout_path is not None and stdout_path.is_file():
        log_text = stdout_path.read_text(encoding="utf-8", errors="replace")
        for saved in parse_capture_saved_paths(log_text):
            norm = normalize_win_path(saved)
            if norm in seen_removed or not saved.is_file():
                continue
            try:
                saved.unlink()
                removed.append(str(saved))
                seen_removed.add(norm)
            except OSError:
                pass
    return removed


def run_monitored_process(
    command: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    stdout_path: Path,
    stderr_path: Path,
    expected_target_exe: Path,
    timeout_seconds: float = 300.0,
    require_target_observation: bool = True,
    capture_output_dir: Path | None = None,
    extra_cleanup_dirs: Sequence[Path] = (),
    abort_on_low_integrity: bool = True,
    process_inspector: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Launch a command in a Win32 Job Object + IOCP and inspect every child's TokenIntegrityLevel.

    Immediately terminates the entire job if a target child process runs below
    Medium integrity (SECURITY_MANDATORY_MEDIUM_RID), cleaning up any partial
    Nsight trace/capture artifacts so no deceptive trace is produced.
    """
    _require_windows()
    if not command:
        raise ValueError("Command must not be empty")
    inspector = process_inspector or query_process_integrity
    expected_target_resolved = Path(expected_target_exe).resolve(strict=False)

    pre_existing_artifacts: set[str] = set()
    if capture_output_dir is not None and capture_output_dir.is_dir():
        pre_existing_artifacts = {
            item.relative_to(capture_output_dir).as_posix()
            for item in capture_output_dir.rglob("*")
            if item.is_file()
        }
    extra_pre_snapshots: list[tuple[Path, set[str]]] = []
    for extra_dir in extra_cleanup_dirs:
        if extra_dir.is_dir():
            extra_pre_snapshots.append((
                extra_dir,
                {
                    item.relative_to(extra_dir).as_posix()
                    for item in extra_dir.rglob("*")
                    if item.is_file()
                },
            ))

    job = _KERNEL32.CreateJobObjectW(None, None)
    if not job:
        err = ctypes.get_last_error()
        raise OSError(err, f"CreateJobObjectW failed (Win32 {err})")

    iocp = _KERNEL32.CreateIoCompletionPort(_INVALID_HANDLE_VALUE, None, 0, 1)
    if not iocp:
        err = ctypes.get_last_error()
        _KERNEL32.CloseHandle(job)
        raise OSError(err, f"CreateIoCompletionPort failed (Win32 {err})")

    limits = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _KERNEL32.SetInformationJobObject(
        job,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
        ctypes.byref(limits),
        ctypes.sizeof(limits),
    ):
        err = ctypes.get_last_error()
        _KERNEL32.CloseHandle(iocp)
        _KERNEL32.CloseHandle(job)
        raise OSError(err, f"SetInformationJobObject(ExtendedLimit) failed (Win32 {err})")

    assoc = _JOBOBJECT_ASSOCIATE_COMPLETION_PORT(ctypes.c_void_p(1), iocp)
    if not _KERNEL32.SetInformationJobObject(
        job,
        _JOB_OBJECT_ASSOCIATE_COMPLETION_PORT_INFO,
        ctypes.byref(assoc),
        ctypes.sizeof(assoc),
    ):
        err = ctypes.get_last_error()
        _KERNEL32.CloseHandle(iocp)
        _KERNEL32.CloseHandle(job)
        raise OSError(err, f"SetInformationJobObject(CompletionPort) failed (Win32 {err})")

    stdout_handle = _create_inheritable_log_handle(stdout_path)
    stderr_handle = _create_inheritable_log_handle(stderr_path)
    stdin_handle = _create_inheritable_nul_handle()

    pi = _PROCESS_INFORMATION()
    si = _STARTUPINFOW()
    si.cb = ctypes.sizeof(_STARTUPINFOW)
    si.dwFlags = _STARTF_USESTDHANDLES | _STARTF_USESHOWWINDOW
    si.wShowWindow = _SW_HIDE
    si.hStdInput = stdin_handle
    si.hStdOutput = stdout_handle
    si.hStdError = stderr_handle

    cmdline_str = subprocess.list2cmdline([str(arg) for arg in command])
    cmdline_buf = ctypes.create_unicode_buffer(cmdline_str)
    env_buf = _encode_unicode_environment(env)
    creation_flags = _CREATE_SUSPENDED | _CREATE_NO_WINDOW
    if env_buf is not None:
        creation_flags |= _CREATE_UNICODE_ENVIRONMENT

    started = time.monotonic()
    try:
        launched = _KERNEL32.CreateProcessW(
            None,
            cmdline_buf,
            None,
            None,
            True,
            creation_flags,
            ctypes.byref(env_buf) if env_buf is not None else None,
            str(cwd),
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        launch_error = ctypes.get_last_error()
    finally:
        _KERNEL32.CloseHandle(stdin_handle)
        _KERNEL32.CloseHandle(stdout_handle)
        _KERNEL32.CloseHandle(stderr_handle)

    if not launched:
        _KERNEL32.CloseHandle(iocp)
        _KERNEL32.CloseHandle(job)
        raise OSError(launch_error, f"CreateProcessW failed for '{command[0]}' (Win32 {launch_error})")

    observed: dict[int, dict[str, Any]] = {}
    low_violations: list[dict[str, Any]] = []
    timed_out = False
    launcher_info: dict[str, Any] | None = None

    def inspect_pid(pid: int) -> None:
        if pid in observed and observed[pid].get("tokenIntegrity") is not None:
            return
        try:
            info = inspector(pid)
        except OSError as exc:
            # Record failed lookup if never seen; do not fabricate Medium integrity.
            observed.setdefault(
                pid,
                {
                    "pid": int(pid),
                    "imagePath": None,
                    "matchedTarget": False,
                    "tokenIntegrity": None,
                    "inspectionError": str(exc),
                    "observedUtc": utc_now_iso(),
                },
            )
            return
        image_path = info.get("imagePath")
        matched = paths_refer_to_same_file(image_path, expected_target_resolved)
        token_info = info["tokenIntegrity"]
        record = {
            "pid": int(pid),
            "imagePath": image_path,
            "matchedTarget": matched,
            "tokenIntegrity": token_info,
            "observedUtc": utc_now_iso(),
        }
        observed[pid] = record
        if matched and not token_info["mediumOrHigher"]:
            low_violations.append(record)

    try:
        if not _KERNEL32.AssignProcessToJobObject(job, pi.hProcess):
            err = ctypes.get_last_error()
            _KERNEL32.TerminateProcess(pi.hProcess, 1)
            raise OSError(err, f"AssignProcessToJobObject failed (Win32 {err})")

        # Inspect root launcher while suspended so its token is always recorded.
        inspect_pid(int(pi.dwProcessId))
        launcher_info = observed.get(int(pi.dwProcessId))

        if _KERNEL32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            err = ctypes.get_last_error()
            _KERNEL32.TerminateJobObject(job, 1)
            raise OSError(err, f"ResumeThread failed (Win32 {err})")

        deadline = started + timeout_seconds
        job_drained = False
        root_exited = False

        while not job_drained:
            if low_violations and abort_on_low_integrity:
                _KERNEL32.TerminateJobObject(job, EXIT_LOW_INTEGRITY)
                break
            if time.monotonic() > deadline:
                timed_out = True
                _KERNEL32.TerminateJobObject(job, 1)
                break

            msg_id = wintypes.DWORD(0)
            completion_key = ctypes.c_size_t(0)
            overlapped_val = ctypes.c_size_t(0)
            got_msg = _KERNEL32.GetQueuedCompletionStatus(
                iocp,
                ctypes.byref(msg_id),
                ctypes.byref(completion_key),
                ctypes.byref(overlapped_val),
                25,
            )
            if got_msg:
                if msg_id.value == _JOB_OBJECT_MSG_NEW_PROCESS:
                    inspect_pid(int(overlapped_val.value))
                elif msg_id.value == _JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO:
                    job_drained = True
            else:
                err = ctypes.get_last_error()
                if err != _ERROR_WAIT_TIMEOUT:
                    break

            # Secondary kernel poll of active job PIDs catches any process whose
            # initial notification raced with handle inspection.
            active_pids = _query_job_pids(job)
            for active_pid in active_pids:
                if active_pid not in observed:
                    inspect_pid(active_pid)

            if not root_exited and _KERNEL32.WaitForSingleObject(pi.hProcess, 0) == _WAIT_OBJECT_0:
                root_exited = True

            if low_violations and abort_on_low_integrity:
                _KERNEL32.TerminateJobObject(job, EXIT_LOW_INTEGRITY)
                break

            if root_exited and not active_pids and not got_msg:
                job_drained = True

        _KERNEL32.WaitForSingleObject(pi.hProcess, 5000)
        exit_code = wintypes.DWORD(1)
        if not _KERNEL32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code)):
            exit_code = wintypes.DWORD(1)
        exit_code_int = int(exit_code.value)
    finally:
        _KERNEL32.TerminateJobObject(job, 1)
        _KERNEL32.CloseHandle(pi.hThread)
        _KERNEL32.CloseHandle(pi.hProcess)
        _KERNEL32.CloseHandle(iocp)
        _KERNEL32.CloseHandle(job)

    duration = round(time.monotonic() - started, 4)
    observed_list = list(observed.values())
    target_processes = [row for row in observed_list if row["matchedTarget"]]

    if timed_out:
        _cleanup_partial_capture_artifacts(
            capture_output_dir, pre_existing_artifacts, extra_pre_snapshots, stdout_path=stdout_path
        )
        raise TimeoutError(f"Monitored process timed out after {timeout_seconds}s: {cmdline_str}")

    if low_violations:
        removed = _cleanup_partial_capture_artifacts(
            capture_output_dir, pre_existing_artifacts, extra_pre_snapshots, stdout_path=stdout_path
        )
        first = low_violations[0]
        tok = first["tokenIntegrity"]
        launcher_tok = launcher_info["tokenIntegrity"] if launcher_info and launcher_info.get("tokenIntegrity") else None
        launcher_desc = (
            f"{launcher_tok['level']} (RID {launcher_tok['rid']})" if launcher_tok else "unknown"
        )
        exc = LowIntegrityError(
            f"Target child process launched at below-Medium TokenIntegrityLevel: "
            f"pid={first['pid']}, exe='{first['imagePath']}', "
            f"targetIntegrity={tok['level']} (RID {tok['rid']}, {tok['sid']}), "
            f"launcherIntegrity={launcher_desc}. "
            f"Refusing capture (removed {len(removed)} partial artifact(s)). "
            f"Stage EXE and sibling DLLs via byte-copy into a fresh Medium directory."
        )
        exc.details = {  # type: ignore[attr-defined]
            "launcher": launcher_info,
            "observedProcesses": observed_list,
            "targetProcesses": target_processes,
            "lowViolations": low_violations,
            "removedPartialArtifacts": removed,
            "exitCode": exit_code_int,
            "durationSeconds": duration,
        }
        raise exc

    if require_target_observation and not any(
        row.get("tokenIntegrity") is not None for row in target_processes
    ):
        removed = _cleanup_partial_capture_artifacts(
            capture_output_dir, pre_existing_artifacts, extra_pre_snapshots, stdout_path=stdout_path
        )
        raise IntegrityError(
            f"Could not observe TokenIntegrityLevel of the actual target child process "
            f"'{expected_target_resolved}' (observed {len(observed_list)} process(es); "
            f"removed {len(removed)} partial artifact(s)). "
            f"Refusing to assume Medium integrity without direct child token observation."
        )

    return {
        "command": [str(arg) for arg in command],
        "launcher": launcher_info,
        "observedProcesses": observed_list,
        "targetProcesses": target_processes,
        "exitCode": exit_code_int,
        "durationSeconds": duration,
        "stdoutLog": str(stdout_path),
        "stderrLog": str(stderr_path),
    }


# ---------------------------------------------------------------------------
# Pure byte-copy staging and SHA-256 verification
# ---------------------------------------------------------------------------

def collect_runtime_files(source_exe: Path, extra_exes: Sequence[str] = ()) -> list[Path]:
    exe = Path(source_exe).resolve()
    if not exe.is_file() or exe.suffix.lower() != ".exe":
        raise ValueError(f"Target executable must be an existing .exe file: {exe}")
    source_dir = exe.parent
    files: dict[str, Path] = {exe.name.casefold(): exe}
    for dll in sorted(source_dir.glob("*.dll"), key=lambda p: p.name.casefold()):
        if dll.is_file():
            files[dll.name.casefold()] = dll.resolve()
    requested_helpers = list(AUTO_HELPER_EXES.get(exe.name.casefold(), ())) + list(extra_exes)
    for helper_name in requested_helpers:
        helper_path = (source_dir / helper_name).resolve()
        if helper_path.is_file():
            files[helper_path.name.casefold()] = helper_path
        elif helper_name in extra_exes:
            raise FileNotFoundError(f"Requested extra executable not found next to {exe}: {helper_path}")
    return sorted(files.values(), key=lambda p: (p.suffix.lower() != ".exe", p.name.casefold()))


def byte_copy_file(source: Path, destination: Path) -> tuple[str, int]:
    """Copy raw bytes from source to a freshly created destination file without copying security descriptors."""
    hasher = hashlib.sha256()
    total_bytes = 0
    with Path(source).open("rb") as src, Path(destination).open("wb") as dst:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
            hasher.update(chunk)
            total_bytes += len(chunk)
    return hasher.hexdigest(), total_bytes


def stage_runtime(
    source_exe: Path,
    stage_dir: Path,
    *,
    extra_exes: Sequence[str] = (),
    allow_existing: bool = False,
    file_label_query: Callable[[Path], dict[str, Any]] | None = None,
    host_integrity_query: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Byte-copy target EXE + sibling DLLs into a fresh Medium directory and verify SHA-256 + labels."""
    label_query = file_label_query or query_file_integrity_label
    host_info = (host_integrity_query or query_process_integrity)()
    host_token = host_info["tokenIntegrity"]
    if not host_token["mediumOrHigher"]:
        raise LowIntegrityError(
            f"Staging host process runs below Medium integrity ({host_token['level']} RID {host_token['rid']}); "
            f"cannot create a Medium-integrity staged runtime directory."
        )

    source_exe = Path(source_exe).resolve()
    stage_dir = Path(stage_dir).resolve()
    if paths_refer_to_same_file(stage_dir, source_exe.parent):
        raise ValueError("Staging directory must be distinct from the build output directory")

    runtime_files = collect_runtime_files(source_exe, extra_exes=extra_exes)
    stage_dir.mkdir(parents=True, exist_ok=allow_existing)
    if not allow_existing:
        # Ensure directory is freshly populated without leftover binaries.
        if any(stage_dir.iterdir()):
            raise ValueError(f"Staging directory must be empty: {stage_dir}")

    stage_dir_label = label_query(stage_dir)
    if stage_dir_label["belowMedium"]:
        raise LowIntegrityError(
            f"Fresh staging directory '{stage_dir}' inherited a below-Medium mandatory label "
            f"({stage_dir_label['effectiveLevel']} RID {stage_dir_label['effectiveRid']}); "
            f"choose a staging root outside Low-integrity directories."
        )

    source_records: dict[str, dict[str, Any]] = {}
    staged_records: dict[str, dict[str, Any]] = {}

    for src in runtime_files:
        src_label = label_query(src)
        dst = stage_dir / src.name
        src_hash, copied_bytes = byte_copy_file(src, dst)
        # Re-read the staged file independently from disk to prove on-disk byte integrity.
        dst_hash = sha256_file(dst)
        dst_size = dst.stat().st_size
        if dst_hash != src_hash or dst_size != copied_bytes:
            raise StagingHashMismatchError(
                f"Staged file SHA-256 mismatch for '{src.name}': source={src_hash} staged={dst_hash}"
            )
        dst_label = label_query(dst)
        if dst_label["belowMedium"]:
            raise LowIntegrityError(
                f"Staged binary '{dst}' still has below-Medium integrity label "
                f"({dst_label['effectiveLevel']} RID {dst_label['effectiveRid']}); "
                f"check parent directory mandatory labels."
            )
        source_records[src.name] = {
            "path": str(src),
            "sha256": src_hash,
            "sizeBytes": copied_bytes,
            "fileIntegrityLabel": src_label,
        }
        staged_records[dst.name] = {
            "path": str(dst),
            "sha256": dst_hash,
            "sizeBytes": dst_size,
            "fileIntegrityLabel": dst_label,
        }

    staged_exe = stage_dir / source_exe.name
    return {
        "protocol": STAGING_PROTOCOL,
        "stagedUtc": utc_now_iso(),
        "host": host_info,
        "sourceRuntime": {
            "executable": str(source_exe),
            "directory": str(source_exe.parent),
            "exeFileIntegrityLabel": source_records[source_exe.name]["fileIntegrityLabel"],
            "files": source_records,
        },
        "stagedRuntime": {
            "staged": True,
            "executable": str(staged_exe),
            "directory": str(stage_dir),
            "directoryIntegrityLabel": stage_dir_label,
            "exeFileIntegrityLabel": staged_records[source_exe.name]["fileIntegrityLabel"],
            "sha256Verified": True,
            "files": staged_records,
        },
    }


def verify_staged_runtime_against_source(
    source_runtime: dict[str, Any],
    staged_runtime: dict[str, Any],
    *,
    file_label_query: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-verify every source and staged EXE/DLL SHA-256 on disk against the current build."""
    label_query = file_label_query or query_file_integrity_label
    source_files = source_runtime.get("files", {})
    staged_files = staged_runtime.get("files", {})
    if not source_files:
        raise StagingHashMismatchError("Source runtime file inventory is empty")

    source_exe = Path(source_runtime["executable"]).resolve()
    current_source_paths = collect_runtime_files(
        source_exe,
        extra_exes=[
            name for name in source_files
            if name.lower().endswith(".exe") and name.casefold() != source_exe.name.casefold()
        ],
    )
    current_names = {p.name for p in current_source_paths}
    if current_names != set(source_files):
        raise StagingHashMismatchError(
            f"Build directory DLL/EXE set drifted: recorded={sorted(source_files)} current={sorted(current_names)}"
        )

    for name, rec in source_files.items():
        src_path = Path(rec["path"])
        if not src_path.is_file():
            raise StagingHashMismatchError(f"Missing source binary: {src_path}")
        actual_src_hash = sha256_file(src_path)
        if actual_src_hash != rec["sha256"]:
            raise StagingHashMismatchError(
                f"Source build changed for '{name}': manifest={rec['sha256']} current={actual_src_hash}"
            )

    if staged_runtime.get("staged"):
        if set(staged_files) != set(source_files):
            raise StagingHashMismatchError(
                f"Staged file set does not match source build: source={sorted(source_files)} staged={sorted(staged_files)}"
            )
        for name, rec in staged_files.items():
            dst_path = Path(rec["path"])
            if not dst_path.is_file():
                raise StagingHashMismatchError(f"Missing staged binary: {dst_path}")
            actual_dst_hash = sha256_file(dst_path)
            expected_hash = source_files[name]["sha256"]
            if actual_dst_hash != rec["sha256"] or actual_dst_hash != expected_hash:
                raise StagingHashMismatchError(
                    f"Staged binary SHA-256 mismatch for '{name}': "
                    f"source={expected_hash} manifest={rec['sha256']} onDisk={actual_dst_hash}"
                )
            dst_label = label_query(dst_path)
            if dst_label["belowMedium"]:
                raise LowIntegrityError(
                    f"Staged binary '{dst_path}' has below-Medium integrity label "
                    f"({dst_label['effectiveLevel']} RID {dst_label['effectiveRid']})"
                )

    return {"verified": True, "fileCount": len(source_files), "staged": bool(staged_runtime.get("staged"))}


def inspect_unstaged_runtime(
    source_exe: Path,
    *,
    extra_exes: Sequence[str] = (),
    file_label_query: Callable[[Path], dict[str, Any]] | None = None,
    host_integrity_query: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inventory an unstaged build executable and sibling DLLs without modifying them."""
    label_query = file_label_query or query_file_integrity_label
    host_info = (host_integrity_query or query_process_integrity)()
    exe = Path(source_exe).resolve()
    runtime_files = collect_runtime_files(exe, extra_exes=extra_exes)
    records: dict[str, dict[str, Any]] = {}
    for path in runtime_files:
        records[path.name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "sizeBytes": path.stat().st_size,
            "fileIntegrityLabel": label_query(path),
        }
    return {
        "host": host_info,
        "sourceRuntime": {
            "executable": str(exe),
            "directory": str(exe.parent),
            "exeFileIntegrityLabel": records[exe.name]["fileIntegrityLabel"],
            "files": records,
        },
        "stagedRuntime": {
            "staged": False,
            "executable": str(exe),
            "directory": str(exe.parent),
            "exeFileIntegrityLabel": records[exe.name]["fileIntegrityLabel"],
            "sha256Verified": True,
            "files": records,
        },
    }


# ---------------------------------------------------------------------------
# Tool / GPU / Driver discovery
# ---------------------------------------------------------------------------

def _version_sort_key(path: Path) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", path.name)
    return tuple(int(part) for part in numbers) if numbers else (0,)


def discover_nsight_tools(
    ngfx_path: Path | None = None,
    ngfx_replay_path: Path | None = None,
    nsight_root: Path | None = None,
) -> dict[str, Path | None]:
    resolved_ngfx: Path | None = None
    resolved_replay: Path | None = None

    if ngfx_path is not None:
        resolved_ngfx = Path(ngfx_path).resolve()
        if not resolved_ngfx.is_file():
            raise FileNotFoundError(f"ngfx executable not found: {resolved_ngfx}")
    elif nsight_root is not None:
        candidate = Path(nsight_root).resolve() / NSIGHT_HOST_SUBPATH / "ngfx.exe"
        if not candidate.is_file():
            raise FileNotFoundError(f"ngfx.exe not found under {nsight_root}")
        resolved_ngfx = candidate
    else:
        installs = sorted(
            DEFAULT_NSIGHT_INSTALL_PARENT.glob("Nsight Graphics *"),
            key=_version_sort_key,
            reverse=True,
        )
        for root in installs:
            candidate = root / NSIGHT_HOST_SUBPATH / "ngfx.exe"
            if candidate.is_file():
                resolved_ngfx = candidate.resolve()
                break

    if ngfx_replay_path is not None:
        resolved_replay = Path(ngfx_replay_path).resolve()
        if not resolved_replay.is_file():
            raise FileNotFoundError(f"ngfx-replay executable not found: {resolved_replay}")
    elif resolved_ngfx is not None:
        sibling = resolved_ngfx.with_name("ngfx-replay.exe")
        if sibling.is_file():
            resolved_replay = sibling.resolve()

    return {"ngfx": resolved_ngfx, "ngfxReplay": resolved_replay}


def query_tool_version(executable: Path) -> str:
    completed = subprocess.run(
        [str(executable), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    combined = "\n".join(part for part in (completed.stdout or "", completed.stderr or "") if part).strip()
    version_line = None
    for line in combined.splitlines():
        text = line.strip()
        if VERSION_LINE_RE.match(text):
            version_line = text
            break
    # Nsight Graphics ngfx.exe --version prints a Version line and exits with code 1,
    # whereas ngfx-replay.exe --version exits with code 0. Accept exit code 1 only
    # when an explicit "Version <major>.<minor>..." line is present.
    if completed.returncode in (0, 1) and version_line is not None:
        return version_line
    if completed.returncode == 0 and combined:
        for line in combined.splitlines():
            text = line.strip()
            if "version" in text.lower():
                return text
        return combined.splitlines()[-1].strip()
    raise RuntimeError(
        f"Failed to query version from '{executable}' (exit {completed.returncode}): {combined}"
    )


def query_nsight_metadata(
    ngfx_path: Path,
    ngfx_replay_path: Path | None = None,
    activity: str | None = None,
) -> dict[str, Any]:
    ngfx = Path(ngfx_path).resolve()
    replay = Path(ngfx_replay_path).resolve() if ngfx_replay_path else None
    if replay is None:
        sibling = ngfx.with_name("ngfx-replay.exe")
        if sibling.is_file():
            replay = sibling.resolve()
    return {
        "ngfxPath": str(ngfx),
        "ngfxVersion": query_tool_version(ngfx),
        "ngfxSha256": sha256_file(ngfx),
        "ngfxReplayPath": str(replay) if replay else None,
        "ngfxReplayVersion": query_tool_version(replay) if replay else None,
        "ngfxReplaySha256": sha256_file(replay) if replay else None,
        "activity": activity,
    }


def query_gpu_driver_info(require_driver: bool = False) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        if require_driver:
            raise RuntimeError(f"Failed to query NVIDIA GPU/driver version via nvidia-smi: {exc}") from exc
        return {"available": False, "driverVersion": None, "devices": [], "error": str(exc)}

    devices = []
    drivers = set()
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            devices.append({"name": parts[0], "uuid": parts[1], "driverVersion": parts[2]})
            drivers.add(parts[2])
    driver_version = next(iter(sorted(drivers))) if len(drivers) == 1 else ", ".join(sorted(drivers)) or None
    if require_driver and not driver_version:
        raise RuntimeError("nvidia-smi returned no GPU driver version")
    return {
        "available": bool(devices),
        "driverVersion": driver_version,
        "devices": devices,
    }


def query_git_commit(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return (completed.stdout or "").strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# Artifact & workload validation helpers
# ---------------------------------------------------------------------------

def snapshot_scene_stream_sources(repo_root: Path) -> dict[str, tuple[int, int]]:
    directory = Path(repo_root) / ".cache" / "scene-streams"
    if not directory.is_dir():
        return {}
    result: dict[str, tuple[int, int]] = {}
    for item in directory.glob("*.source"):
        if item.is_file():
            stat = item.stat()
            result[item.name] = (stat.st_mtime_ns, stat.st_size)
    return result


def diff_scene_stream_sources(
    repo_root: Path,
    before: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    directory = Path(repo_root) / ".cache" / "scene-streams"
    if not directory.is_dir():
        return []
    written: list[dict[str, Any]] = []
    for item in sorted(directory.glob("*.source"), key=lambda p: p.name):
        if not item.is_file():
            continue
        stat = item.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if before.get(item.name) == stamp:
            continue
        lines = [line.strip() for line in item.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        written.append({
            "path": str(item.resolve()),
            "name": item.name,
            "sizeBytes": stat.st_size,
            "sha256": sha256_file(item),
            "sceneSource": lines[0] if len(lines) >= 1 else None,
            "streamKey": lines[1] if len(lines) >= 2 else None,
            "valid": len(lines) >= 2 and stat.st_size > 0,
        })
    return written


def find_html_report(rhi_output_dir: Path, before: set[str] | None = None) -> dict[str, Any] | None:
    root = Path(rhi_output_dir)
    if not root.is_dir():
        return None
    previous = before or set()
    candidates = [
        p for p in sorted(root.glob("reports/*/report.html"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
        if p.is_file() and str(p.resolve()) not in previous
    ]
    if not candidates:
        return None
    report = candidates[0].resolve()
    text = report.read_text(encoding="utf-8", errors="replace")
    size = report.stat().st_size
    return {
        "path": str(report),
        "sizeBytes": size,
        "sha256": sha256_file(report),
        "valid": size > 0 and "<html" in text.lower(),
    }


def snapshot_directory_files(directory: Path, suffixes: tuple[str, ...] | None = None) -> set[str]:
    if not directory.is_dir():
        return set()
    files: set[str] = set()
    for item in directory.rglob("*"):
        if not item.is_file():
            continue
        if suffixes is None or item.suffix.lower() in suffixes:
            files.add(str(item.resolve()))
    return files


def detect_log_failures(combined_log: str) -> list[str]:
    found: list[str] = []
    for code, pattern in FAILURE_LOG_PATTERNS:
        if pattern.search(combined_log):
            found.append(code)
    return found


def validate_workload_evidence(
    *,
    profile: str,
    exit_code: int,
    combined_log: str,
    expect_patterns: Sequence[str] = (),
    rhi_output_dir: Path | None = None,
    html_report: dict[str, Any] | None = None,
    require_html_report: bool = False,
    scene_stream_files: Sequence[dict[str, Any]] = (),
    require_scene_stream_write: bool = False,
    capture_artifact: Path | None = None,
    trace_artifact: Path | None = None,
    activity: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, Any] = {}

    log_failures = detect_log_failures(combined_log)
    checks["logFailures"] = log_failures
    if log_failures:
        errors.append(f"Capture log contains failure signature(s): {', '.join(log_failures)}")

    if exit_code != 0:
        errors.append(f"Capture process exited with non-zero code {exit_code}")

    if require_html_report:
        if html_report is None or not html_report.get("valid"):
            errors.append("Required HTML report (reports/*/report.html) was not written or is invalid")
        checks["htmlReportWritten"] = bool(html_report and html_report.get("valid"))

    if require_scene_stream_write:
        valid_sources = [entry for entry in scene_stream_files if entry.get("valid")]
        checks["sceneStreamSourceCount"] = len(valid_sources)
        if not valid_sources:
            errors.append(
                "Required PROJECT_SOURCE_DIR/.cache/scene-streams/*.source source-identity file was not written"
            )

    if activity == "Graphics Capture":
        if capture_artifact is None or not capture_artifact.is_file() or capture_artifact.stat().st_size == 0:
            errors.append("Graphics Capture did not produce a non-empty .ngfx-capture artifact")
        checks["captureArtifactPresent"] = bool(
            capture_artifact and capture_artifact.is_file() and capture_artifact.stat().st_size > 0
        )
    elif activity == "GPU Trace Profiler":
        if trace_artifact is None or not trace_artifact.is_file() or trace_artifact.stat().st_size == 0:
            errors.append("GPU Trace Profiler did not produce a non-empty .ngfx-gputrace artifact")
        checks["traceArtifactPresent"] = bool(
            trace_artifact and trace_artifact.is_file() and trace_artifact.stat().st_size > 0
        )

    non_ui_only_verified = False
    if profile == "editor-smoke":
        has_render_graph = "[Smoke] Recorded RenderGraph preview" in combined_log
        has_present = "[Smoke] Presented editor frame" in combined_log
        checks["recordedRenderGraphPreview"] = has_render_graph
        checks["presentedEditorFrame"] = has_present
        if not has_render_graph:
            errors.append("Editor capture log is missing '[Smoke] Recorded RenderGraph preview' (possible UI-only capture)")
        if not has_present:
            errors.append("Editor capture log is missing '[Smoke] Presented editor frame'")
        non_ui_only_verified = has_render_graph and has_present and not log_failures
    elif profile == "rhi-vsm-acceptance":
        if rhi_output_dir is None:
            errors.append("rhi-vsm-acceptance profile requires --rhi-output-dir")
        else:
            report_path = rhi_output_dir / "VirtualShadowMapAcceptance.json"
            if not report_path.is_file():
                errors.append(f"Missing VSM acceptance report: {report_path}")
            else:
                data = load_json(report_path)
                cases = data.get("cases", [])
                passed = data.get("status") == "passed" and bool(cases) and all(
                    c.get("status") == "passed" and bool(c.get("frames")) for c in cases
                )
                checks["vsmAcceptancePassed"] = passed
                if not passed:
                    errors.append("VirtualShadowMapAcceptance.json does not record a passing rendered workload")
                if any("sdkTrace" in c for c in cases):
                    sdk_ok = all(c.get("sdkTrace", {}).get("complete") is True for c in cases)
                    checks["sdkTraceComplete"] = sdk_ok
                    if not sdk_ok:
                        errors.append("VirtualShadowMapAcceptance.json sdkTrace.complete is not true")
                non_ui_only_verified = passed and not log_failures
    elif profile == "rhi-test":
        has_passed = "[  PASSED  ]" in combined_log
        has_failed = "[  FAILED  ]" in combined_log
        has_skipped = "[  SKIPPED ]" in combined_log
        checks["gtestPassed"] = has_passed
        checks["gtestFailed"] = has_failed
        checks["gtestSkipped"] = has_skipped
        if not has_passed or has_failed or has_skipped:
            errors.append("RHI test workload did not pass cleanly without skips/failures")
        non_ui_only_verified = has_passed and not has_failed and not has_skipped and not log_failures
    elif profile == "custom":
        if not expect_patterns:
            errors.append("custom workload profile requires at least one --expect-log-pattern to prove non-UI-only workload")
        non_ui_only_verified = bool(expect_patterns) and not log_failures
    else:
        raise ValueError(f"Unknown workload profile: {profile}")

    matched_patterns = {}
    for pattern in expect_patterns:
        matched = bool(re.search(pattern, combined_log, re.MULTILINE))
        matched_patterns[pattern] = matched
        if not matched:
            errors.append(f"Expected workload log pattern not found: {pattern}")
            non_ui_only_verified = False
    if matched_patterns:
        checks["expectedPatterns"] = matched_patterns

    if errors:
        raise CaptureValidationError("; ".join(errors))

    return {
        "profile": profile,
        "nonUiOnlyVerified": non_ui_only_verified,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# High-level commands: probe, capture, replay, verify
# ---------------------------------------------------------------------------

def build_ngfx_command(
    *,
    ngfx_exe: Path,
    activity: str,
    target_exe: Path,
    working_dir: Path,
    capture_output_dir: Path,
    target_args: str = "",
    target_env: dict[str, str] | None = None,
    frame_index: int | None = None,
    frame_count: int | None = None,
    hud_position: str | None = None,
    architecture: str | None = None,
    metric_set_name: str | None = None,
    start_with_ngfx_sdk: bool = False,
    stop_with_ngfx_sdk: bool = False,
    max_duration_ms: int | None = None,
    set_gpu_clocks: str | None = None,
    auto_export: bool = False,
    trace_timeout: int | None = None,
    extra_ngfx_args: Sequence[str] = (),
) -> list[str]:
    cmd = [
        str(Path(ngfx_exe).resolve()),
        "--activity",
        activity,
        "--verbose",
        "--exe",
        str(Path(target_exe).resolve()),
        "--dir",
        str(Path(working_dir).resolve()),
        "--output-dir",
        str(Path(capture_output_dir).resolve()),
    ]
    if target_args:
        cmd.extend(["--args", target_args])
    if target_env:
        env_text = "; ".join(f"{k}={v}" for k, v in sorted(target_env.items())) + ";"
        cmd.extend(["--env", env_text])

    if activity == "Graphics Capture":
        if frame_index is not None:
            if frame_index <= 1:
                raise ValueError("--frame-index must be greater than 1 (1-based Nsight Graphics Capture requirement)")
            cmd.extend(["--frame-index", str(frame_index)])
        if frame_count is not None:
            if frame_count < 1:
                raise ValueError("--frame-count must be >= 1")
            cmd.extend(["--frame-count", str(frame_count)])
        if hud_position is not None:
            cmd.extend(["--hud-position", hud_position])
    elif activity == "GPU Trace Profiler":
        if start_with_ngfx_sdk:
            cmd.append("--start-with-ngfx-sdk")
        if stop_with_ngfx_sdk:
            cmd.append("--stop-with-ngfx-sdk")
        if max_duration_ms is not None:
            cmd.extend(["--max-duration-ms", str(max_duration_ms)])
        if architecture:
            cmd.extend(["--architecture", architecture])
        if metric_set_name:
            cmd.extend(["--metric-set-name", metric_set_name])
        if set_gpu_clocks:
            cmd.extend(["--set-gpu-clocks", set_gpu_clocks])
        if auto_export:
            cmd.append("--auto-export")
        if trace_timeout is not None:
            cmd.extend(["--trace-timeout", str(trace_timeout)])

    cmd.extend(extra_ngfx_args)
    return cmd


def run_native_html_report_probe(
    *,
    rhi_exe: Path,
    output_dir: Path,
    stage_dir: Path | None,
    ngfx_exe: Path | None,
    activity: str = "Graphics Capture",
    timeout_seconds: float = 120.0,
    working_dir: Path = ROOT,
    stage: bool = True,
) -> dict[str, Any]:
    """Run a native zero-test GTest probe to verify child TokenIntegrityLevel and HTML report write."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if stage:
        if stage_dir is None:
            stage_dir = output_dir / "staged-html-probe"
        staging_info = stage_runtime(rhi_exe, stage_dir)
    else:
        staging_info = inspect_unstaged_runtime(rhi_exe)

    launch_exe = Path(staging_info["stagedRuntime"]["executable"]).resolve()
    report_out = output_dir / "rhi-probe-output"
    report_out.mkdir(parents=True, exist_ok=True)
    before_reports = snapshot_directory_files(report_out, suffixes=(".html",))
    probe_args = [
        f"--gtest_filter={ZERO_TEST_FILTER}",
        "--rhi-no-validation",
        "--rhi-html-report",
        "--output-dir",
        str(report_out),
    ]

    capture_tmp = output_dir / "ngfx-probe-output"
    capture_tmp.mkdir(parents=True, exist_ok=True)
    if ngfx_exe is not None:
        command = build_ngfx_command(
            ngfx_exe=ngfx_exe,
            activity=activity,
            target_exe=launch_exe,
            working_dir=working_dir,
            capture_output_dir=capture_tmp,
            target_args=subprocess.list2cmdline(probe_args),
        )
    else:
        command = [str(launch_exe), *probe_args]

    execution = run_monitored_process(
        command,
        cwd=working_dir,
        env=dict(os.environ),
        stdout_path=output_dir / "probe-stdout.log",
        stderr_path=output_dir / "probe-stderr.log",
        expected_target_exe=launch_exe,
        timeout_seconds=timeout_seconds,
        require_target_observation=True,
        capture_output_dir=capture_tmp,
    )
    stdout_text = Path(execution["stdoutLog"]).read_text(encoding="utf-8", errors="replace")
    stderr_text = Path(execution["stderrLog"]).read_text(encoding="utf-8", errors="replace")
    combined = stdout_text + "\n" + stderr_text
    report_info = find_html_report(report_out, before=before_reports)
    if execution["exitCode"] != 0 or report_info is None or not report_info["valid"] or "HTML report failed" in combined:
        raise CaptureValidationError(
            f"Native zero-test HTML report probe failed (exit={execution['exitCode']}, "
            f"report={report_info}); inspect {execution['stdoutLog']} and {execution['stderrLog']}"
        )
    return {
        "sourceRuntime": staging_info["sourceRuntime"],
        "stagedRuntime": staging_info["stagedRuntime"],
        "targetProcesses": execution["targetProcesses"],
        "launcher": execution["launcher"],
        "exitCode": execution["exitCode"],
        "htmlReport": report_info,
        "stdoutLog": execution["stdoutLog"],
        "stderrLog": execution["stderrLog"],
    }


def _find_new_artifact(directory: Path, before: set[str], suffix: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = [
        p.resolve()
        for p in sorted(directory.rglob(f"*{suffix}"), key=lambda item: item.stat().st_mtime_ns, reverse=True)
        if p.is_file() and str(p.resolve()) not in before and p.stat().st_size > 0
    ]
    return matches[0] if matches else None


def relocate_capture_artifact(saved_path: Path, capture_dir: Path) -> tuple[Path, str, str | None]:
    """Ensure a Graphics Capture artifact resides inside capture_dir and return (path, sha256, original_path)."""
    src = Path(saved_path).resolve()
    if not src.is_file() or src.stat().st_size == 0:
        raise CaptureValidationError(f"Saved Nsight capture file is missing or empty: {src}")
    src_sha = sha256_file(src)
    capture_root = Path(capture_dir).resolve()
    capture_root.mkdir(parents=True, exist_ok=True)
    try:
        src.relative_to(capture_root)
        return src, src_sha, None
    except ValueError:
        pass

    destination = capture_root / src.name
    counter = 1
    while destination.exists():
        destination = capture_root / f"{src.stem}-{counter}{src.suffix}"
        counter += 1

    try:
        src.replace(destination)
        return destination.resolve(), src_sha, str(src)
    except OSError:
        copied_sha, _ = byte_copy_file(src, destination)
        verified_sha = sha256_file(destination)
        if copied_sha != src_sha or verified_sha != src_sha:
            raise StagingHashMismatchError(
                f"Capture relocation SHA-256 mismatch for '{src.name}': source={src_sha} dest={verified_sha}"
            )
        try:
            src.unlink()
        except OSError:
            pass
        return destination.resolve(), verified_sha, str(src)


def parse_env_overrides(entries: Sequence[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in entries:
        if "=" not in item:
            raise ValueError(f"Environment override must be KEY=VALUE: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty environment variable name in: {item}")
        overrides[key] = value
    return overrides


def execute_capture(
    *,
    source_exe: Path,
    output_dir: Path,
    activity: str,
    workload_profile: str,
    ngfx_path: Path | None = None,
    ngfx_replay_path: Path | None = None,
    nsight_root: Path | None = None,
    stage: bool = True,
    stage_dir: Path | None = None,
    extra_exes: Sequence[str] = (),
    working_dir: Path = ROOT,
    repo_root: Path = ROOT,
    target_args: str = "",
    env_overrides: dict[str, str] | None = None,
    frame_index: int | None = None,
    frame_count: int | None = None,
    hud_position: str | None = None,
    architecture: str | None = None,
    metric_set_name: str | None = None,
    start_with_ngfx_sdk: bool = False,
    stop_with_ngfx_sdk: bool = False,
    max_duration_ms: int | None = None,
    set_gpu_clocks: str | None = None,
    auto_export: bool = False,
    trace_timeout: int | None = None,
    extra_ngfx_args: Sequence[str] = (),
    rhi_output_dir: Path | None = None,
    require_html_report: bool = False,
    html_report_probe_exe: Path | None = None,
    require_scene_stream_write: bool = False,
    expect_log_patterns: Sequence[str] = (),
    timeout_seconds: float = 300.0,
    verify_replay: bool = False,
    replay_loop_count: int = 3,
    require_driver: bool = True,
) -> dict[str, Any]:
    """Run full pre-capture staging/integrity check, Nsight capture, validation, and manifest export."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_dir / "CaptureManifest.json"

    tools = discover_nsight_tools(ngfx_path=ngfx_path, ngfx_replay_path=ngfx_replay_path, nsight_root=nsight_root)
    if tools["ngfx"] is None:
        raise FileNotFoundError(
            "Nsight Graphics ngfx.exe was not found; pass --ngfx or --nsight-root"
        )
    nsight_meta = query_nsight_metadata(tools["ngfx"], tools["ngfxReplay"], activity=activity)
    gpu_meta = query_gpu_driver_info(require_driver=require_driver)
    host_info = query_process_integrity()

    manifest: dict[str, Any] = {
        "protocol": PROTOCOL,
        "status": "running",
        "timestampUtc": utc_now_iso(),
        "repositoryRoot": str(Path(repo_root).resolve()),
        "gitCommit": query_git_commit(Path(repo_root).resolve()),
        "host": host_info,
        "nsight": nsight_meta,
        "gpu": gpu_meta,
    }

    try:
        if not host_info["tokenIntegrity"]["mediumOrHigher"]:
            tok = host_info["tokenIntegrity"]
            raise LowIntegrityError(
                f"Capture launcher host runs at below-Medium integrity ({tok['level']} RID {tok['rid']})"
            )

        if stage:
            effective_stage_dir = Path(stage_dir).resolve() if stage_dir else (output_dir / "staged-runtime")
            runtime_info = stage_runtime(source_exe, effective_stage_dir, extra_exes=extra_exes)
        else:
            runtime_info = inspect_unstaged_runtime(source_exe, extra_exes=extra_exes)

        manifest["sourceRuntime"] = runtime_info["sourceRuntime"]
        manifest["stagedRuntime"] = runtime_info["stagedRuntime"]

        # Verify source and staged SHA-256 right before launching Nsight.
        verify_staged_runtime_against_source(manifest["sourceRuntime"], manifest["stagedRuntime"])

        launch_exe = Path(manifest["stagedRuntime"]["executable"]).resolve()
        capture_dir = output_dir / "capture"
        capture_dir.mkdir(parents=True, exist_ok=True)
        default_captures_dir = default_nsight_graphics_captures_dir()
        before_captures = snapshot_directory_files(capture_dir, suffixes=(".ngfx-capture",))
        before_default_captures = (
            snapshot_directory_files(default_captures_dir, suffixes=(".ngfx-capture",))
            if activity == "Graphics Capture"
            else set()
        )
        before_traces = snapshot_directory_files(capture_dir, suffixes=(".ngfx-gputrace",))
        before_scene_streams = snapshot_scene_stream_sources(repo_root)
        before_rhi_reports = (
            snapshot_directory_files(rhi_output_dir, suffixes=(".html",))
            if rhi_output_dir is not None
            else set()
        )

        html_probe_record: dict[str, Any] | None = None
        if html_report_probe_exe is not None:
            # A zero-test GTest binary does not present a swapchain, so running it under
            # ngfx.exe Graphics Capture times out waiting for attachable Presents. Launch
            # the staged native binary directly under the Win32 JobObject + IOCP monitor.
            html_probe_record = run_native_html_report_probe(
                rhi_exe=html_report_probe_exe,
                output_dir=output_dir / "html-report-probe",
                stage_dir=output_dir / "staged-html-probe" if stage else None,
                ngfx_exe=None,
                activity="Graphics Capture",
                timeout_seconds=min(timeout_seconds, 120.0),
                working_dir=working_dir,
                stage=stage,
            )
            manifest["htmlReportProbe"] = html_probe_record

        env = dict(os.environ)
        if env_overrides:
            env.update(env_overrides)

        command = build_ngfx_command(
            ngfx_exe=tools["ngfx"],
            activity=activity,
            target_exe=launch_exe,
            working_dir=working_dir,
            capture_output_dir=capture_dir,
            target_args=target_args,
            target_env=None,
            frame_index=frame_index,
            frame_count=frame_count,
            hud_position=hud_position,
            architecture=architecture,
            metric_set_name=metric_set_name,
            start_with_ngfx_sdk=start_with_ngfx_sdk,
            stop_with_ngfx_sdk=stop_with_ngfx_sdk,
            max_duration_ms=max_duration_ms,
            set_gpu_clocks=set_gpu_clocks,
            auto_export=auto_export,
            trace_timeout=trace_timeout,
            extra_ngfx_args=extra_ngfx_args,
        )

        extra_cleanup = (default_captures_dir,) if activity == "Graphics Capture" else ()
        execution = run_monitored_process(
            command,
            cwd=working_dir,
            env=env,
            stdout_path=output_dir / "stdout.log",
            stderr_path=output_dir / "stderr.log",
            expected_target_exe=launch_exe,
            timeout_seconds=timeout_seconds,
            require_target_observation=True,
            capture_output_dir=capture_dir,
            extra_cleanup_dirs=extra_cleanup,
        )
        manifest["launcherProcess"] = execution["launcher"]
        manifest["targetProcesses"] = execution["targetProcesses"]
        manifest["observedProcesses"] = execution["observedProcesses"]

        # Re-verify source and staged SHA-256 after capture to rule out concurrent rebuild drift.
        verify_staged_runtime_against_source(manifest["sourceRuntime"], manifest["stagedRuntime"])

        stdout_text = Path(execution["stdoutLog"]).read_text(encoding="utf-8", errors="replace")
        stderr_text = Path(execution["stderrLog"]).read_text(encoding="utf-8", errors="replace")
        combined_log = stdout_text + "\n" + stderr_text

        capture_artifact: Path | None = None
        capture_sha: str | None = None
        original_saved_path: str | None = None
        if activity == "Graphics Capture":
            # ngfx.exe Graphics Capture ignores --output-dir and prints "Capture saved to:\n    <path>".
            saved_candidates = [
                p for p in parse_capture_saved_paths(combined_log)
                if p.is_file() and p.stat().st_size > 0
            ]
            raw_capture = saved_candidates[-1] if saved_candidates else (
                _find_new_artifact(capture_dir, before_captures, ".ngfx-capture")
                or _find_new_artifact(default_captures_dir, before_default_captures, ".ngfx-capture")
            )
            if raw_capture is not None:
                capture_artifact, capture_sha, original_saved_path = relocate_capture_artifact(
                    raw_capture, capture_dir
                )
        else:
            capture_artifact = _find_new_artifact(capture_dir, before_captures, ".ngfx-capture")
            if capture_artifact is not None:
                capture_sha = sha256_file(capture_artifact)

        trace_artifact = _find_new_artifact(capture_dir, before_traces, ".ngfx-gputrace")
        scene_stream_files = diff_scene_stream_sources(repo_root, before_scene_streams)

        html_report: dict[str, Any] | None = None
        if rhi_output_dir is not None:
            html_report = find_html_report(rhi_output_dir, before=before_rhi_reports)
        elif html_probe_record is not None:
            html_report = html_probe_record["htmlReport"]

        workload_validation = validate_workload_evidence(
            profile=workload_profile,
            exit_code=execution["exitCode"],
            combined_log=combined_log,
            expect_patterns=expect_log_patterns,
            rhi_output_dir=rhi_output_dir,
            html_report=html_report,
            require_html_report=require_html_report or html_probe_record is not None,
            scene_stream_files=scene_stream_files,
            require_scene_stream_write=require_scene_stream_write,
            capture_artifact=capture_artifact,
            trace_artifact=trace_artifact,
            activity=activity,
        )

        manifest["artifacts"] = {
            "capturePath": str(capture_artifact) if capture_artifact else None,
            "captureSha256": capture_sha,
            "captureSizeBytes": capture_artifact.stat().st_size if capture_artifact else None,
            "originalNsightSavedPath": original_saved_path,
            "tracePath": str(trace_artifact) if trace_artifact else None,
            "traceSha256": sha256_file(trace_artifact) if trace_artifact else None,
            "traceSizeBytes": trace_artifact.stat().st_size if trace_artifact else None,
            "htmlReportPath": html_report["path"] if html_report else None,
            "htmlReportSha256": html_report["sha256"] if html_report else None,
            "htmlReportSizeBytes": html_report["sizeBytes"] if html_report else None,
            "sceneStreamSourceFiles": scene_stream_files,
            "stdoutLog": execution["stdoutLog"],
            "stderrLog": execution["stderrLog"],
        }
        manifest["workload"] = {
            "command": command,
            "workingDirectory": str(Path(working_dir).resolve()),
            "exitCode": execution["exitCode"],
            "durationSeconds": execution["durationSeconds"],
            **workload_validation,
        }
        manifest["status"] = "passed"
        save_json(manifest_path, manifest)

        if verify_replay:
            replay_result = replay_from_manifest(
                manifest_path,
                ngfx_replay_path=tools["ngfxReplay"],
                loop_count=replay_loop_count,
            )
            manifest["replay"] = replay_result
            save_json(manifest_path, manifest)

        return {"manifestPath": str(manifest_path), "manifest": manifest}
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        manifest["errorType"] = type(exc).__name__
        details = getattr(exc, "details", None)
        if isinstance(details, dict):
            manifest.update({
                "launcherProcess": details.get("launcher"),
                "targetProcesses": details.get("targetProcesses", []),
                "observedProcesses": details.get("observedProcesses", []),
                "lowIntegrityViolations": details.get("lowViolations", []),
                "removedPartialArtifacts": details.get("removedPartialArtifacts", []),
            })
        save_json(manifest_path, manifest)
        raise


def replay_from_manifest(
    manifest_path: Path,
    *,
    ngfx_replay_path: Path | None = None,
    loop_count: int = 3,
    extra_replay_args: Sequence[str] = (),
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Replay the .ngfx-capture recorded in CaptureManifest.json using ngfx-replay --present-hidden."""
    manifest_path = Path(manifest_path).resolve()
    manifest = load_json(manifest_path)
    if manifest.get("protocol") != PROTOCOL or manifest.get("status") != "passed":
        raise CaptureValidationError("Cannot replay from an incomplete or failed CaptureManifest.json")
    if loop_count < 1:
        raise ValueError("loop_count must be >= 1")

    artifacts = manifest.get("artifacts", {})
    capture_str = artifacts.get("capturePath")
    expected_sha = artifacts.get("captureSha256")
    if not capture_str or not expected_sha:
        raise CaptureValidationError("Manifest does not contain a replayable Graphics Capture (.ngfx-capture) path")

    capture_path = Path(capture_str)
    if not capture_path.is_file() or capture_path.suffix.lower() != ".ngfx-capture":
        raise CaptureValidationError(f"Manifest capturePath is missing or not a .ngfx-capture file: {capture_path}")
    actual_sha = sha256_file(capture_path)
    if actual_sha != expected_sha:
        raise StagingHashMismatchError(
            f"Capture artifact SHA-256 mismatch before replay: manifest={expected_sha} onDisk={actual_sha}"
        )

    replay_exe: Path | None = None
    if ngfx_replay_path is not None:
        replay_exe = Path(ngfx_replay_path).resolve()
    elif manifest.get("nsight", {}).get("ngfxReplayPath"):
        replay_exe = Path(manifest["nsight"]["ngfxReplayPath"]).resolve()
    else:
        replay_exe = discover_nsight_tools()["ngfxReplay"]

    if replay_exe is None or not replay_exe.is_file():
        raise FileNotFoundError(f"ngfx-replay executable not found: {replay_exe}")

    command = [
        str(replay_exe),
        "--present-hidden",
        "--loop-count",
        str(loop_count),
        *extra_replay_args,
        str(capture_path),
    ]
    stdout_log = manifest_path.parent / "replay-stdout.log"
    stderr_log = manifest_path.parent / "replay-stderr.log"
    started = time.monotonic()
    with stdout_log.open("wb") as out_stream, stderr_log.open("wb") as err_stream:
        completed = subprocess.run(
            command,
            cwd=capture_path.parent,
            stdout=out_stream,
            stderr=err_stream,
            timeout=timeout_seconds,
            check=False,
            creationflags=_CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    duration = round(time.monotonic() - started, 4)
    result = {
        "command": command,
        "capturePath": str(capture_path),
        "captureSha256": actual_sha,
        "presentHidden": True,
        "loopCount": loop_count,
        "exitCode": int(completed.returncode),
        "durationSeconds": duration,
        "stdoutLog": str(stdout_log),
        "stderrLog": str(stderr_log),
        "verified": completed.returncode == 0,
        "verifiedUtc": utc_now_iso(),
    }
    manifest["replay"] = result
    save_json(manifest_path, manifest)
    if completed.returncode != 0:
        raise CaptureValidationError(
            f"ngfx-replay exited with code {completed.returncode}; inspect {stdout_log} and {stderr_log}"
        )
    return result


def verify_manifest(
    manifest_path: Path,
    *,
    check_on_disk_binaries: bool = True,
    require_replay: bool = False,
    require_html_report: bool = False,
    require_scene_stream_write: bool = False,
) -> dict[str, Any]:
    """Validate a CaptureManifest.json offline without re-running Nsight."""
    manifest_path = Path(manifest_path).resolve()
    manifest = load_json(manifest_path)

    if manifest.get("protocol") != PROTOCOL:
        raise CaptureValidationError(f"Unsupported manifest protocol: {manifest.get('protocol')}")
    if manifest.get("status") != "passed":
        raise CaptureValidationError(f"Capture manifest status is not passed: {manifest.get('status')}")

    host_tok = manifest.get("host", {}).get("tokenIntegrity")
    if not isinstance(host_tok, dict) or not is_medium_or_higher(int(host_tok.get("rid", -1))):
        raise LowIntegrityError(f"Manifest host integrity is missing or below Medium: {host_tok}")

    target_procs = manifest.get("targetProcesses", [])
    if not isinstance(target_procs, list) or not target_procs:
        raise IntegrityError("Manifest contains no observed target child process TokenIntegrityLevel records")
    for proc in target_procs:
        tok = proc.get("tokenIntegrity")
        if not isinstance(tok, dict) or not is_medium_or_higher(int(tok.get("rid", -1))):
            raise LowIntegrityError(f"Manifest target child process ran below Medium integrity: {proc}")

    source_runtime = manifest.get("sourceRuntime", {})
    staged_runtime = manifest.get("stagedRuntime", {})
    source_files = source_runtime.get("files", {})
    staged_files = staged_runtime.get("files", {})
    if not source_files or set(source_files) != set(staged_files):
        raise StagingHashMismatchError("Manifest source and staged runtime file inventories do not match")
    for name, src_rec in source_files.items():
        dst_rec = staged_files[name]
        if not src_rec.get("sha256") or src_rec["sha256"] != dst_rec.get("sha256"):
            raise StagingHashMismatchError(f"Manifest SHA-256 mismatch between source and staged '{name}'")
        dst_label = dst_rec.get("fileIntegrityLabel", {})
        if dst_label.get("belowMedium"):
            raise LowIntegrityError(f"Manifest records below-Medium label on staged file '{name}'")

    if check_on_disk_binaries:
        verify_staged_runtime_against_source(source_runtime, staged_runtime)

    nsight = manifest.get("nsight", {})
    if not nsight.get("ngfxVersion"):
        raise CaptureValidationError("Manifest is missing Nsight Graphics version")
    gpu = manifest.get("gpu", {})
    if not gpu.get("driverVersion"):
        raise CaptureValidationError("Manifest is missing GPU driver version")

    workload = manifest.get("workload", {})
    if workload.get("exitCode") != 0 or workload.get("nonUiOnlyVerified") is not True:
        raise CaptureValidationError("Manifest does not verify a non-UI-only rendered workload")

    artifacts = manifest.get("artifacts", {})
    has_capture = bool(artifacts.get("capturePath"))
    has_trace = bool(artifacts.get("tracePath"))
    if not has_capture and not has_trace:
        raise CaptureValidationError("Manifest records neither a capture nor a trace artifact")

    if has_capture:
        cap_path = Path(artifacts["capturePath"])
        if not cap_path.is_file() or sha256_file(cap_path) != artifacts.get("captureSha256"):
            raise StagingHashMismatchError(f"Capture artifact missing or hash mismatch: {cap_path}")
    if has_trace:
        trace_path = Path(artifacts["tracePath"])
        if not trace_path.is_file() or sha256_file(trace_path) != artifacts.get("traceSha256"):
            raise StagingHashMismatchError(f"Trace artifact missing or hash mismatch: {trace_path}")

    if require_html_report:
        html_path_str = artifacts.get("htmlReportPath")
        html_sha = artifacts.get("htmlReportSha256")
        if not html_path_str or not html_sha:
            raise CaptureValidationError("Manifest is missing required HTML report evidence")
        html_path = Path(html_path_str)
        if not html_path.is_file() or sha256_file(html_path) != html_sha:
            raise StagingHashMismatchError(f"HTML report missing or hash mismatch: {html_path}")

    if require_scene_stream_write:
        sources = artifacts.get("sceneStreamSourceFiles", [])
        if not isinstance(sources, list) or not any(
            entry.get("valid") and entry.get("sceneSource") and entry.get("streamKey") and entry.get("sha256")
            for entry in sources
        ):
            raise CaptureValidationError("Manifest is missing required .cache/scene-streams source-identity evidence")

    if require_replay:
        replay = manifest.get("replay", {})
        if (
            replay.get("verified") is not True
            or replay.get("exitCode") != 0
            or replay.get("presentHidden") is not True
            or int(replay.get("loopCount", 0)) < 1
        ):
            raise CaptureValidationError("Manifest is missing verified ngfx-replay --present-hidden receipt")

    return {
        "verified": True,
        "protocol": PROTOCOL,
        "manifestPath": str(manifest_path),
        "hostIntegrity": host_tok["level"],
        "targetIntegrities": [p["tokenIntegrity"]["level"] for p in target_procs],
        "stagedFileCount": len(staged_files),
        "nsightVersion": nsight["ngfxVersion"],
        "driverVersion": gpu["driverVersion"],
        "replayVerified": bool(manifest.get("replay", {}).get("verified")),
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _cmd_stage(args: argparse.Namespace) -> dict[str, Any]:
    result = stage_runtime(
        args.exe,
        args.stage_dir,
        extra_exes=args.extra_exe or (),
        allow_existing=args.allow_existing,
    )
    if args.manifest is not None:
        save_json(args.manifest, result)
    return result


def _cmd_probe(args: argparse.Namespace) -> dict[str, Any]:
    host_info = query_process_integrity()
    source_exe = args.exe.resolve()
    file_label = query_file_integrity_label(source_exe)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage:
        runtime_info = stage_runtime(
            source_exe,
            args.stage_dir.resolve() if args.stage_dir else (output_dir / "staged-runtime"),
            extra_exes=args.extra_exe or (),
        )
    else:
        runtime_info = inspect_unstaged_runtime(source_exe, extra_exes=args.extra_exe or ())

    launch_exe = Path(runtime_info["stagedRuntime"]["executable"]).resolve()
    env = dict(os.environ)
    overrides = parse_env_overrides(args.env or ())
    env.update(overrides)

    if args.native_html_report_probe:
        # Native zero-test GTest runs without a swapchain Present; launch directly under
        # the Win32 JobObject + IOCP monitor so TokenIntegrityLevel and reports/*/report.html
        # are checked without triggering ngfx Graphics Capture's 30s Present attach timeout.
        probe = run_native_html_report_probe(
            rhi_exe=launch_exe,
            output_dir=output_dir / "html-probe",
            stage_dir=None,
            ngfx_exe=None,
            activity=args.activity,
            timeout_seconds=args.timeout,
            working_dir=args.working_dir.resolve(),
            stage=False,
        )
        summary = {
            "status": "passed",
            "host": host_info,
            "sourceExeFileLabel": file_label,
            "staged": bool(args.stage),
            "targetProcesses": probe["targetProcesses"],
            "htmlReport": probe["htmlReport"],
        }
        save_json(output_dir / "ProbeManifest.json", summary)
        return summary

    capture_tmp = output_dir / "ngfx-probe"
    capture_tmp.mkdir(parents=True, exist_ok=True)
    if args.direct:
        if args.target_args:
            raise ValueError("With --direct, pass target arguments via repeatable --target-arg")
        command = [str(launch_exe)] + (args.target_arg or [])
    else:
        ngfx_exe = discover_nsight_tools(ngfx_path=args.ngfx, nsight_root=args.nsight_root)["ngfx"]
        if ngfx_exe is None:
            raise FileNotFoundError("ngfx.exe not found; pass --ngfx, --nsight-root, or --direct")
        joined_args = args.target_args or subprocess.list2cmdline(args.target_arg or [])
        command = build_ngfx_command(
            ngfx_exe=ngfx_exe,
            activity=args.activity,
            target_exe=launch_exe,
            working_dir=args.working_dir.resolve(),
            capture_output_dir=capture_tmp,
            target_args=joined_args,
            target_env=None,
        )

    execution = run_monitored_process(
        command,
        cwd=args.working_dir.resolve(),
        env=env,
        stdout_path=output_dir / "probe-stdout.log",
        stderr_path=output_dir / "probe-stderr.log",
        expected_target_exe=launch_exe,
        timeout_seconds=args.timeout,
        require_target_observation=True,
        capture_output_dir=capture_tmp,
    )
    summary = {
        "status": "passed",
        "host": host_info,
        "sourceExeFileLabel": file_label,
        "staged": bool(args.stage),
        "launcher": execution["launcher"],
        "targetProcesses": execution["targetProcesses"],
        "exitCode": execution["exitCode"],
    }
    save_json(output_dir / "ProbeManifest.json", summary)
    return summary


def _cmd_capture(args: argparse.Namespace) -> dict[str, Any]:
    overrides = parse_env_overrides(args.env or ())
    joined_args = args.target_args or ""
    if args.target_arg:
        extra = subprocess.list2cmdline(args.target_arg)
        joined_args = f"{joined_args} {extra}".strip() if joined_args else extra
    return execute_capture(
        source_exe=args.exe,
        output_dir=args.output_dir,
        activity=args.activity,
        workload_profile=args.workload_profile,
        ngfx_path=args.ngfx,
        ngfx_replay_path=args.ngfx_replay,
        nsight_root=args.nsight_root,
        stage=not args.no_stage,
        stage_dir=args.stage_dir,
        extra_exes=args.extra_exe or (),
        working_dir=args.working_dir,
        repo_root=args.repo_root,
        target_args=joined_args,
        env_overrides=overrides,
        frame_index=args.frame_index,
        frame_count=args.frame_count,
        hud_position=args.hud_position,
        architecture=args.architecture,
        metric_set_name=args.metric_set_name,
        start_with_ngfx_sdk=args.start_with_ngfx_sdk,
        stop_with_ngfx_sdk=args.stop_with_ngfx_sdk,
        max_duration_ms=args.max_duration_ms,
        set_gpu_clocks=args.set_gpu_clocks,
        auto_export=args.auto_export,
        trace_timeout=args.trace_timeout,
        extra_ngfx_args=args.ngfx_arg or (),
        rhi_output_dir=args.rhi_output_dir,
        require_html_report=args.require_html_report,
        html_report_probe_exe=args.html_report_probe_exe,
        require_scene_stream_write=args.require_scene_stream_write,
        expect_log_patterns=args.expect_log_pattern or (),
        timeout_seconds=args.timeout,
        verify_replay=args.verify_replay,
        replay_loop_count=args.replay_loop_count,
    )


def _cmd_replay(args: argparse.Namespace) -> dict[str, Any]:
    return replay_from_manifest(
        args.manifest,
        ngfx_replay_path=args.ngfx_replay,
        loop_count=args.loop_count,
        extra_replay_args=args.replay_arg or (),
        timeout_seconds=args.timeout,
    )


def _cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    return verify_manifest(
        args.manifest,
        check_on_disk_binaries=not args.skip_binary_disk_check,
        require_replay=args.require_replay,
        require_html_report=args.require_html_report,
        require_scene_stream_write=args.require_scene_stream_write,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    stage = subparsers.add_parser("stage", help="Byte-copy EXE and sibling DLLs into a fresh Medium directory")
    stage.add_argument("--exe", type=Path, required=True)
    stage.add_argument("--stage-dir", type=Path, required=True)
    stage.add_argument("--extra-exe", action="append", default=[])
    stage.add_argument("--allow-existing", action="store_true")
    stage.add_argument("--manifest", type=Path)
    stage.set_defaults(handler=_cmd_stage)

    probe = subparsers.add_parser("probe", help="Inspect child process TokenIntegrityLevel (and optional HTML report write)")
    probe.add_argument("--exe", type=Path, required=True)
    probe.add_argument("--output-dir", type=Path, required=True)
    probe.add_argument("--stage", action="store_true")
    probe.add_argument("--stage-dir", type=Path)
    probe.add_argument("--extra-exe", action="append", default=[])
    probe.add_argument("--direct", action="store_true", help="Launch target directly without ngfx.exe")
    probe.add_argument("--ngfx", type=Path)
    probe.add_argument("--nsight-root", type=Path)
    probe.add_argument("--activity", choices=("Graphics Capture", "GPU Trace Profiler"), default="Graphics Capture")
    probe.add_argument("--working-dir", type=Path, default=ROOT)
    probe.add_argument("--target-args", default="")
    probe.add_argument("--target-arg", action="append", default=[])
    probe.add_argument("--env", action="append", default=[])
    probe.add_argument("--native-html-report-probe", action="store_true")
    probe.add_argument("--timeout", type=float, default=120.0)
    probe.set_defaults(handler=_cmd_probe)

    capture = subparsers.add_parser("capture", help="Stage runtime, verify Medium child token, run Nsight capture, write manifest")
    capture.add_argument("--exe", type=Path, required=True)
    capture.add_argument("--output-dir", type=Path, required=True)
    capture.add_argument("--activity", choices=("Graphics Capture", "GPU Trace Profiler"), default="Graphics Capture")
    capture.add_argument(
        "--workload-profile",
        choices=("editor-smoke", "rhi-vsm-acceptance", "rhi-test", "custom"),
        default="editor-smoke",
    )
    capture.add_argument("--no-stage", action="store_true", help="Run original EXE without staging (fails if Low integrity)")
    capture.add_argument("--stage-dir", type=Path)
    capture.add_argument("--extra-exe", action="append", default=[])
    capture.add_argument("--ngfx", type=Path)
    capture.add_argument("--ngfx-replay", type=Path)
    capture.add_argument("--nsight-root", type=Path)
    capture.add_argument("--working-dir", type=Path, default=ROOT)
    capture.add_argument("--repo-root", type=Path, default=ROOT)
    capture.add_argument("--target-args", default="")
    capture.add_argument("--target-arg", action="append", default=[])
    capture.add_argument("--env", action="append", default=[])
    capture.add_argument("--frame-index", type=int)
    capture.add_argument("--frame-count", type=int)
    capture.add_argument("--hud-position")
    capture.add_argument("--architecture")
    capture.add_argument("--metric-set-name")
    capture.add_argument("--start-with-ngfx-sdk", action="store_true")
    capture.add_argument("--stop-with-ngfx-sdk", action="store_true")
    capture.add_argument("--max-duration-ms", type=int)
    capture.add_argument("--set-gpu-clocks", choices=("unaltered", "base", "boost"))
    capture.add_argument("--auto-export", action="store_true")
    capture.add_argument("--trace-timeout", type=int)
    capture.add_argument("--ngfx-arg", action="append", default=[])
    capture.add_argument("--rhi-output-dir", type=Path)
    capture.add_argument("--require-html-report", action="store_true")
    capture.add_argument("--html-report-probe-exe", type=Path)
    capture.add_argument("--require-scene-stream-write", action="store_true")
    capture.add_argument("--expect-log-pattern", action="append", default=[])
    capture.add_argument("--timeout", type=float, default=300.0)
    capture.add_argument("--verify-replay", action="store_true")
    capture.add_argument("--replay-loop-count", type=int, default=3)
    capture.set_defaults(handler=_cmd_capture)

    replay = subparsers.add_parser("replay", help="Replay .ngfx-capture from CaptureManifest.json via ngfx-replay")
    replay.add_argument("--manifest", type=Path, required=True)
    replay.add_argument("--ngfx-replay", type=Path)
    replay.add_argument("--loop-count", type=int, default=3)
    replay.add_argument("--replay-arg", action="append", default=[])
    replay.add_argument("--timeout", type=float, default=300.0)
    replay.set_defaults(handler=_cmd_replay)

    verify = subparsers.add_parser("verify", help="Verify CaptureManifest.json integrity and hashes offline")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--skip-binary-disk-check", action="store_true")
    verify.add_argument("--require-replay", action="store_true")
    verify.add_argument("--require-html-report", action="store_true")
    verify.add_argument("--require-scene-stream-write", action="store_true")
    verify.set_defaults(handler=_cmd_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        output = args.handler(args)
        print(json.dumps(output, indent=2))
        return 0
    except LowIntegrityError as exc:
        print(f"ERROR [LowIntegrity]: {exc}", file=sys.stderr)
        return EXIT_LOW_INTEGRITY
    except (IntegrityError, CaptureValidationError, ValueError, OSError, TimeoutError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
