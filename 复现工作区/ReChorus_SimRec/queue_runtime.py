"""Shared atomic state files, Windows locking, wake lock, and control lease helpers."""

from datetime import datetime, timedelta
import ctypes
from ctypes import wintypes
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT.parent.parent / '.venvs' / 'simrec310' / 'Scripts' / 'python.exe'
PYTHONW = ROOT.parent.parent / '.venvs' / 'simrec310' / 'Scripts' / 'pythonw.exe'
CONTROL = ROOT / '实验控制.json'
STATE = ROOT / '实验状态.json'
PLAN = ROOT / '实验计划.json'
QUEUE_LOG = ROOT / 'queue_output.log'
WATCHDOG_LOG = ROOT / 'watchdog.log'
WATCHDOG_PID = ROOT / 'watchdog.pid'
WATCHDOG_TASK_NAME = 'ReChorus-SimRec-Watchdog'

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
STILL_ACTIVE = 259


def now_dt():
    return datetime.now().astimezone()


def now_iso(timespec=None):
    current = now_dt()
    return current.isoformat(timespec=timespec) if timespec else current.isoformat()


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path, value):
    """Write JSON atomically with brief retries for transient Windows file locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(payload, encoding='utf-8')
        for attempt in range(8):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def append_log(path, message, max_bytes=5 * 1024 * 1024):
    """Append a timestamped log line, rotating the log if it grows beyond max_bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            rotated = path.with_name(path.name + '.1')
            try:
                if rotated.exists():
                    rotated.unlink()
                path.replace(rotated)
            except OSError:
                pass
        line = f'[{now_iso(timespec="seconds")}] {message.rstrip()}\n'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(line)
    except OSError:
        pass


def acquire_lock(name):
    stream = (ROOT / name).open('a+b')
    stream.seek(0)
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        stream.close()
        return None
    return stream


def release_lock(stream):
    if stream is None or getattr(stream, 'closed', False):
        return
    try:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    except (OSError, ValueError):
        pass
    try:
        stream.close()
    except OSError:
        pass


def acquire_queue():
    return acquire_lock('queue.lock')


def acquire_watchdog():
    return acquire_lock('watchdog.lock')


def lock_held(name):
    stream = acquire_lock(name)
    if stream is None:
        return True
    release_lock(stream)
    return False


def queue_running():
    return lock_held('queue.lock')


def worker_running():
    return lock_held('worker.lock')


def watchdog_running():
    return lock_held('watchdog.lock')


def process_alive(pid):
    """Check whether a Windows PID is still active."""
    if not pid:
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == STILL_ACTIVE)
    finally:
        kernel.CloseHandle(handle)


def set_keep_awake(enabled):
    """Prevent Windows idle sleep while GPU training is active."""
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enabled else ES_CONTINUOUS
    try:
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:
        return False


def effective_control():
    """Return active control state, automatically expiring temporary pause leases."""
    control = read_json(CONTROL, None)
    if not isinstance(control, dict) or control.get('action') not in {'run', 'pause'}:
        control = {'action': 'run', 'source': 'default', 'requested_at': now_iso()}
        write_json(CONTROL, control)
        return control
    if control.get('action') == 'pause' and control.get('expires_at'):
        try:
            expires = datetime.fromisoformat(control['expires_at'])
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=now_dt().tzinfo)
            if now_dt() >= expires:
                promoted = {
                    'action': 'run',
                    'source': 'lease_expired',
                    'requested_at': now_iso(),
                    'previous_pause': {
                        'source': control.get('source'),
                        'reason': control.get('reason'),
                        'requested_at': control.get('requested_at'),
                        'expires_at': control.get('expires_at'),
                    },
                }
                write_json(CONTROL, promoted)
                append_log(WATCHDOG_LOG, 'Temporary pause lease expired; control restored to run.')
                return promoted
        except (TypeError, ValueError):
            pass
    return control


def pause_remaining_seconds(control):
    if not isinstance(control, dict) or control.get('action') != 'pause' or not control.get('expires_at'):
        return None
    try:
        expires = datetime.fromisoformat(control['expires_at'])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=now_dt().tzinfo)
        return max(0, int((expires - now_dt()).total_seconds()))
    except (TypeError, ValueError):
        return None


def is_persistent_pause(control):
    return isinstance(control, dict) and control.get('action') == 'pause' and not control.get('expires_at')


def task_past_deadline(task):
    """Return True when a task specifies latest_start_before and current time has passed it."""
    cutoff = task.get('latest_start_before')
    if not cutoff:
        return False
    try:
        dt = datetime.fromisoformat(str(cutoff))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=now_dt().tzinfo)
        return now_dt() >= dt
    except (TypeError, ValueError):
        return False


def has_runnable_tasks(plan=None, state=None):
    """Return True if any non-expired task in plan has not reached a terminal state."""
    plan = plan if plan is not None else read_json(PLAN, {'tasks': []})
    state = state if state is not None else read_json(STATE, {'tasks': {}})
    tasks_state = state.get('tasks', {})
    terminal = {'completed', 'permanent_failed', 'dependency_failed', 'deadline_deferred'}
    for task in plan.get('tasks', []):
        status_name = tasks_state.get(task['name'], {}).get('status', 'pending')
        if status_name not in terminal and not task_past_deadline(task):
            return True
    return False


def _child_pid_tree(root_pid):
    """Collect root_pid and all active descendant PIDs using a Windows process snapshot."""
    try:
        root_pid = int(root_pid)
    except (TypeError, ValueError):
        return []
    kernel = ctypes.windll.kernel32

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ('dwSize', wintypes.DWORD),
            ('cntUsage', wintypes.DWORD),
            ('th32ProcessID', wintypes.DWORD),
            ('th32DefaultHeapID', ctypes.c_size_t),
            ('th32ModuleID', wintypes.DWORD),
            ('cntThreads', wintypes.DWORD),
            ('th32ParentProcessID', wintypes.DWORD),
            ('pcPriClassBase', wintypes.LONG),
            ('dwFlags', wintypes.DWORD),
            ('szExeFile', wintypes.WCHAR * 260),
        ]

    snap = kernel.CreateToolhelp32Snapshot(0x00000002, 0)
    if snap == wintypes.HANDLE(-1).value:
        return [root_pid]
    children = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if kernel.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                children.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
                if not kernel.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        kernel.CloseHandle(snap)

    seen = []
    stack = [root_pid]
    visited = set()
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        seen.append(current)
        stack.extend(children.get(current, ()))
    return seen


def process_cpu_seconds(pid):
    """Return total user+kernel CPU seconds consumed by pid, or None if unavailable."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        created, exited, kern_time, user_time = (
            wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        )
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(kern_time), ctypes.byref(user_time)):
            return None
        k_val = (kern_time.dwHighDateTime << 32) | kern_time.dwLowDateTime
        u_val = (user_time.dwHighDateTime << 32) | user_time.dwLowDateTime
        return (k_val + u_val) / 10_000_000.0
    finally:
        kernel.CloseHandle(handle)


def process_tree_cpu_seconds(root_pid):
    """Sum CPU seconds across root_pid and all its live descendants, or None if none alive."""
    total = 0.0
    any_alive = False
    for pid in _child_pid_tree(root_pid):
        cpu = process_cpu_seconds(pid)
        if cpu is not None:
            total += cpu
            any_alive = True
    return total if any_alive else None


def kill_process_tree(pid):
    """Force-terminate a Windows process and its child tree (e.g., hung venv + worker)."""
    if not pid:
        return
    try:
        subprocess.run(
            ['taskkill.exe', '/F', '/T', '/PID', str(int(pid))],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=10, creationflags=subprocess.CREATE_NO_WINDOW
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    kernel = ctypes.windll.kernel32
    for target in reversed(_child_pid_tree(pid)):
        if process_alive(target):
            handle = kernel.OpenProcess(0x0001, False, target)
            if handle:
                try:
                    kernel.TerminateProcess(handle, 1)
                finally:
                    kernel.CloseHandle(handle)


def gpu_activity(gpu_arg='0'):
    """Return (util_gpu, util_mem, free_mb, total_mb) for the target GPU via nvidia-smi, or None."""
    target = str(gpu_arg or '').split(',')[0].strip()
    if not target:
        return None
    try:
        result = subprocess.run(
            ['nvidia-smi', f'--id={target}',
             '--query-gpu=utilization.gpu,utilization.memory,memory.free,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=5, creationflags=subprocess.CREATE_NO_WINDOW
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        line = result.stdout.strip().splitlines()[0]
        parts = [int(float(x.strip())) for x in line.split(',')[:4]]
        if len(parts) == 4:
            return parts[0], parts[1], parts[2], parts[3]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def gpu_free_mb(gpu_arg='0'):
    """Query free/total VRAM in MiB for the target GPU via nvidia-smi, or None."""
    info = gpu_activity(gpu_arg)
    if info is None:
        return None
    return info[2], info[3]


def launch_detached(script_path, *args, log_path=None, windowless_gui=False):
    """Launch a detached background Python process without console window flashing."""
    exe = PYTHONW if (windowless_gui and PYTHONW.exists()) else PYTHON
    cmd = [str(exe), '-u', str(script_path), *args]
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    flags = (subprocess.DETACHED_PROCESS if exe == PYTHONW else subprocess.CREATE_NO_WINDOW) | subprocess.CREATE_NEW_PROCESS_GROUP
    if log_path is not None:
        with Path(log_path).open('a', encoding='utf-8') as output:
            return subprocess.Popen(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                    env=env, creationflags=flags)
    return subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=env, creationflags=flags)
