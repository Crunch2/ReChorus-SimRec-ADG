# -*- coding: UTF-8 -*-
"""Isolated resumable queue runner for SimRecADG experiments."""

import ctypes
from datetime import datetime
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

QUEUE_DIR = Path(__file__).resolve().parent
ROOT = QUEUE_DIR.parent
SRC_DIR = ROOT / 'src'
PYTHON = ROOT.parent.parent / '.venvs' / 'simrec310' / 'Scripts' / 'python.exe'
PLAN = QUEUE_DIR / 'adg_plan.json'
CONTROL = QUEUE_DIR / 'adg_control.json'
STATE = QUEUE_DIR / 'adg_state.json'
QUEUE_LOG = QUEUE_DIR / 'adg_queue.log'
QUEUE_LOCK = QUEUE_DIR / 'queue.lock'

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
MAX_TRANSIENT_RETRIES = 2
RETRY_BACKOFF_SECONDS = 30


def now_iso():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(payload, encoding='utf-8')
        for attempt in range(8):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def append_log(message):
    try:
        with QUEUE_LOG.open('a', encoding='utf-8') as stream:
            stream.write(f'[{now_iso()}] {message}\n')
    except OSError:
        pass


def acquire_lock(path):
    stream = Path(path).open('a+b')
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


def set_keep_awake(active):
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if active else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def control_action():
    return read_json(CONTROL, {'action': 'pause'}).get('action', 'pause')


def latest_epoch(run_dir):
    history = read_json(Path(run_dir) / 'best.last.json', [])
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        return int(history[-1].get('epoch', len(history)))
    return 0


def is_transient_error(log_path):
    try:
        text = Path(log_path).read_text(encoding='utf-8', errors='replace')[-4000:].lower()
    except OSError:
        return False
    markers = ('cuda', 'cublas', 'cudnn', 'out of memory', 'permissionerror', 'winerror 5', 'oserror')
    return any(m in text for m in markers) and 'filenotfounderror' not in text and 'unrecognized arguments' not in text


def _resolve_task_path(value):
    p = Path(value)
    if p.is_absolute():
        return value
    norm = value.replace('\\', '/').lstrip('./')
    repo_root = ROOT.parents[1]
    if norm.startswith('复现工作区/') or (repo_root / norm).exists():
        return str((repo_root / norm).resolve())
    if norm.startswith(('runs/', 'data/')):
        return str((ROOT / norm).resolve())
    return value


def build_command(task):
    entry = Path(task['entry_point'])
    if not entry.is_absolute():
        entry = ROOT / entry
    args = list(task['args'])
    # Ensure runner-managed resume and control file flags are clean and unique.
    path_flags = {'--teacher_path', '--model_path', '--log_file', '--path'}
    cleaned = []
    i = 0
    while i < len(args):
        item = args[i]
        if item in ('--resume', '--control_file'):
            i += 2
            continue
        if item in path_flags and i + 1 < len(args):
            cleaned.extend([item, _resolve_task_path(args[i + 1])])
            i += 2
            continue
        cleaned.append(item)
        i += 1
    return [str(PYTHON), '-u', str(entry)] + cleaned + ['--resume', '1', '--control_file', str(CONTROL)]


def run_queue():
    lock = acquire_lock(QUEUE_LOCK)
    if lock is None:
        return 0
    set_keep_awake(True)
    append_log(f'ADG queue started (pid={os.getpid()}).')
    try:
        plan = read_json(PLAN, {'tasks': []})
        state = read_json(STATE, {'status': 'paused', 'current_task': None, 'tasks': {}})
        state.setdefault('tasks', {})
        state['pid'] = os.getpid()
        state['status'] = 'running'
        state['updated_at'] = now_iso()
        write_json(STATE, state)

        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = '2'
        env['MKL_NUM_THREADS'] = '2'
        env['PYTHONUTF8'] = '1'

        for task in plan.get('tasks', []):
            name = task['name']
            run_dir = ROOT / 'runs' / name
            result_path = run_dir / 'best.results.json'
            rec = state['tasks'].setdefault(name, {})

            if rec.get('status') == 'completed' and result_path.is_file():
                continue

            if control_action() == 'pause':
                state['status'] = 'paused'
                state['current_task'] = None
                state['updated_at'] = now_iso()
                write_json(STATE, state)
                append_log('Pause requested before starting next task; exiting cleanly.')
                return 0

            run_dir.mkdir(parents=True, exist_ok=True)
            console_log = run_dir / 'console.log'
            command = build_command(task)

            attempt = 0
            while True:
                attempt += 1
                state['current_task'] = name
                state['status'] = 'running'
                state['updated_at'] = now_iso()
                rec.update({
                    'status': 'running',
                    'run_dir': str(run_dir),
                    'result': str(result_path),
                    'attempts': int(rec.get('attempts', 0)) + 1,
                    'started_at': now_iso(),
                    'last_error': None,
                })
                write_json(STATE, state)
                append_log(f'Starting task {name} (attempt {attempt}).')

                creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                with console_log.open('a', encoding='utf-8') as out:
                    out.write(f'\n--- [{now_iso()}] RUN {name} (attempt {attempt}) ---\n')
                    out.flush()
                    proc = subprocess.Popen(
                        command,
                        cwd=str(SRC_DIR),
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        env=env,
                        creationflags=creationflags,
                    )
                    rec['child_pid'] = proc.pid
                    write_json(STATE, state)
                    code = proc.wait()

                rec.pop('child_pid', None)
                rec['return_code'] = code
                rec['finished_at'] = now_iso()
                rec['last_epoch'] = latest_epoch(run_dir)

                if code == 0 and result_path.is_file():
                    rec['status'] = 'completed'
                    state['current_task'] = None
                    state['updated_at'] = now_iso()
                    write_json(STATE, state)
                    append_log(f'Completed task {name}.')
                    break

                if code == 75 or (control_action() == 'pause' and code != 0):
                    rec['status'] = 'paused'
                    state['status'] = 'paused'
                    state['current_task'] = name
                    state['updated_at'] = now_iso()
                    write_json(STATE, state)
                    append_log(f'Paused task {name} cleanly at epoch {rec["last_epoch"]} (code={code}).')
                    return 0

                if attempt <= MAX_TRANSIENT_RETRIES and is_transient_error(console_log):
                    append_log(f'Task {name} hit transient error (code={code}); retrying in {RETRY_BACKOFF_SECONDS}s.')
                    rec['last_error'] = f'transient exit code {code}'
                    state['updated_at'] = now_iso()
                    write_json(STATE, state)
                    time.sleep(RETRY_BACKOFF_SECONDS)
                    if control_action() == 'pause':
                        rec['status'] = 'paused'
                        state['status'] = 'paused'
                        state['updated_at'] = now_iso()
                        write_json(STATE, state)
                        return 0
                    continue

                rec['status'] = 'failed'
                rec['last_error'] = f'exit code {code}'
                state['status'] = 'failed'
                state['current_task'] = name
                state['updated_at'] = now_iso()
                write_json(STATE, state)
                append_log(f'Task {name} failed with code={code}; stopping queue.')
                return code or 1

        state['status'] = 'completed'
        state['current_task'] = None
        state['updated_at'] = now_iso()
        write_json(STATE, state)
        append_log('All tasks in adg_plan.json completed.')
        return 0
    finally:
        set_keep_awake(False)
        release_lock(lock)


if __name__ == '__main__':
    raise SystemExit(run_queue())
