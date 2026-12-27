"""Execute ReChorus experiments with wake lock, checkpoint resume, GPU wait, and transient retry."""

import os
import math
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from queue_runtime import (
    ROOT,
    PYTHON,
    STATE,
    PLAN,
    QUEUE_LOG,
    acquire_queue,
    append_log,
    effective_control,
    gpu_activity,
    gpu_free_mb,
    kill_process_tree,
    now_iso,
    process_tree_cpu_seconds,
    read_json,
    release_lock,
    set_keep_awake,
    task_past_deadline,
    worker_running,
    write_json,
)

MAX_RETRIES = 5
RETRY_BACKOFFS = [15, 30, 60, 120, 180]
DEFAULT_MIN_VRAM_MB = 512
OOM_RECOVERY_VRAM_MB = 1024
MIN_FREE_DISK_BYTES = 1024 ** 3
POLL_CHILD_SECONDS = 10
WAKE_JUMP_SECONDS = 45.0
POST_WAKE_STALL_SECONDS = 240.0
NORMAL_IDLE_STALL_SECONDS = 1200.0
HARD_SILENCE_SECONDS = 2400.0
CPU_SAMPLE_MIN_SECONDS = 50.0


def now():
    return now_iso(timespec='seconds')


def save(state):
    state['updated_at'] = now()
    write_json(STATE, state)


def extract_arg(args, flag):
    try:
        index = args.index(flag)
    except ValueError:
        return None
    return args[index + 1] if index + 1 < len(args) else None


def tail_lines(path, limit=25):
    try:
        lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
        return '\n'.join(lines[-limit:])
    except OSError:
        return ''


def classify_failure(code, log_tail):
    """Return (is_permanent, summary) based on exit code and trailing log lines."""
    lowered = log_tail.lower()
    permanent_markers = [
        'resume configuration changed',
        'filenotfounderror',
        'no published matrix splits found',
        'undefined evaluation metric',
        'unrecognized arguments',
    ]
    for marker in permanent_markers:
        if marker in lowered:
            return True, f'Permanent error ({marker}, code={code})'
    if 'outofmemoryerror' in lowered or 'cuda out of memory' in lowered:
        return False, f'CUDA out of memory (code={code})'
    transient_markers = ('cuda', 'cublas', 'cudnn', 'nccl', 'nvml', 'driver', 'device')
    if any(marker in lowered for marker in transient_markers):
        return False, f'Transient CUDA/GPU error (code={code})'
    win_markers = ('permissionerror', 'winerror 5', 'brokenpipeerror', 'oserror', 'memoryerror')
    if any(marker in lowered for marker in win_markers):
        return False, f'Transient Windows/OS error (code={code})'
    return False, f'Process exited with code {code}'


def latest_run_mtime(folder):
    """Return latest mtime across active output/checkpoint files in a run directory."""
    latest = 0.0
    for name in ('console.log', 'training.log', 'best.last.pt', 'best.last.json',
                 'best.pt', 'best.validation.json', 'best.results.json'):
        path = folder / name
        try:
            if path.exists():
                latest = max(latest, path.stat().st_mtime)
        except OSError:
            pass
    return latest


def completed_epochs(folder):
    """Return highest completed epoch recorded in best.last.json, or 0."""
    history = read_json(folder / 'best.last.json', [])
    if isinstance(history, list) and history:
        last = history[-1]
        if isinstance(last, dict):
            return int(last.get('epoch', len(history)))
    return 0


def monitor_child_process(child, folder, gpu_arg, task_name):
    """Wait for child while refreshing wake lock and detecting sleep/CUDA hangs."""
    prev_wall = time.time()
    last_mtime = latest_run_mtime(folder)
    last_progress_mono = time.monotonic()
    last_wake_mono = None
    cpu_window_start = time.monotonic()
    cpu_window_val = process_tree_cpu_seconds(child.pid)

    while True:
        code = child.poll()
        if code is not None:
            return code, 'exited'

        set_keep_awake(True)
        wall_now = time.time()
        mono_now = time.monotonic()
        wall_gap = wall_now - prev_wall
        prev_wall = wall_now

        if wall_gap > POLL_CHILD_SECONDS + WAKE_JUMP_SECONDS:
            append_log(
                QUEUE_LOG,
                f'Detected system sleep/wake jump (+{int(wall_gap)}s) while running {task_name}; monitoring recovery.'
            )
            last_wake_mono = mono_now
            cpu_window_start = mono_now
            cpu_window_val = process_tree_cpu_seconds(child.pid)

        current_mtime = latest_run_mtime(folder)
        if current_mtime > last_mtime:
            last_mtime = current_mtime
            last_progress_mono = mono_now
            cpu_window_start = mono_now
            cpu_window_val = process_tree_cpu_seconds(child.pid)
        else:
            stalled_s = mono_now - last_progress_mono
            cpu_now = process_tree_cpu_seconds(child.pid)
            cpu_elapsed = mono_now - cpu_window_start
            if cpu_window_val is None or cpu_now is None or cpu_elapsed < CPU_SAMPLE_MIN_SECONDS:
                cpu_rate = None
            else:
                cpu_rate = max(0.0, cpu_now - cpu_window_val) / cpu_elapsed
                if cpu_elapsed >= 120.0:
                    cpu_window_start = mono_now
                    cpu_window_val = cpu_now

            if cpu_rate is not None and cpu_rate < 0.03:
                act = gpu_activity(gpu_arg) if gpu_arg else None
                gpu_idle = (act is None) or (act[0] <= 2)
                if (last_wake_mono is not None
                        and (mono_now - last_wake_mono) >= POST_WAKE_STALL_SECONDS
                        and (mono_now - last_wake_mono) <= 900.0
                        and stalled_s >= POST_WAKE_STALL_SECONDS
                        and gpu_idle):
                    append_log(
                        QUEUE_LOG,
                        f'Worker {task_name} froze after wake (no progress {int(stalled_s)}s, '
                        f'cpu_rate={cpu_rate:.3f}); restarting from checkpoint.'
                    )
                    kill_process_tree(child.pid)
                    try:
                        child.wait(timeout=10)
                    except subprocess.SubprocessError:
                        pass
                    return -99, 'hung_after_wake'

                if stalled_s >= NORMAL_IDLE_STALL_SECONDS and gpu_idle:
                    append_log(
                        QUEUE_LOG,
                        f'Worker {task_name} stalled (no progress {int(stalled_s)}s, '
                        f'cpu_rate={cpu_rate:.3f}); restarting from checkpoint.'
                    )
                    kill_process_tree(child.pid)
                    try:
                        child.wait(timeout=10)
                    except subprocess.SubprocessError:
                        pass
                    return -98, 'stalled'

            if stalled_s >= HARD_SILENCE_SECONDS:
                append_log(
                    QUEUE_LOG,
                    f'Worker {task_name} produced no output/checkpoint updates for {int(stalled_s)}s; restarting.'
                )
                kill_process_tree(child.pid)
                try:
                    child.wait(timeout=10)
                except subprocess.SubprocessError:
                    pass
                return -98, 'stalled'

        time.sleep(POLL_CHILD_SECONDS)


def interruptible_sleep(seconds, state=None):
    """Sleep in short slices while keeping the system awake and watching for pause."""
    deadline = time.monotonic() + max(0, seconds)
    while time.monotonic() < deadline:
        set_keep_awake(True)
        if effective_control()['action'] != 'run':
            return False
        time.sleep(min(2.0, max(0.2, deadline - time.monotonic())))
    return effective_control()['action'] == 'run'


def wait_for_worker_clear(state, timeout=600):
    """Wait for an existing orphaned worker process to finish before launching another."""
    if not worker_running():
        return True
    append_log(QUEUE_LOG, 'Detected active worker.lock; waiting for existing worker to finish.')
    state['waiting_reason'] = 'worker_lock_active'
    save(state)
    deadline = time.monotonic() + timeout
    while worker_running() and time.monotonic() < deadline:
        if not interruptible_sleep(3, state):
            state.pop('waiting_reason', None)
            save(state)
            return False
    state.pop('waiting_reason', None)
    save(state)
    return not worker_running()


def wait_for_resources(state, gpu_arg, min_vram_mb, timeout=900):
    """Ensure disk headroom and free GPU VRAM are available before spawning a worker."""
    deadline = time.monotonic() + timeout
    announced = False
    while True:
        set_keep_awake(True)
        if effective_control()['action'] != 'run':
            state.pop('waiting_reason', None)
            save(state)
            return False, 'paused'
        free_disk = shutil.disk_usage(ROOT).free
        if free_disk < MIN_FREE_DISK_BYTES:
            if not announced:
                append_log(QUEUE_LOG, f'Low disk space ({free_disk / (1024**3):.2f} GiB free); waiting.')
                announced = True
            state['waiting_reason'] = 'low_disk_space'
            save(state)
            if time.monotonic() >= deadline:
                return False, 'Insufficient free disk space (< 1 GiB).'
            if not interruptible_sleep(10, state):
                return False, 'paused'
            continue
        vram = gpu_free_mb(gpu_arg)
        if gpu_arg and vram is not None and vram[0] < min_vram_mb:
            if not announced:
                append_log(QUEUE_LOG, f'GPU {gpu_arg} free VRAM low ({vram[0]} MiB < {min_vram_mb} MiB); waiting for competing process.')
                announced = True
            state['waiting_reason'] = f'gpu_vram_low ({vram[0]} MiB free)'
            save(state)
            if time.monotonic() >= deadline:
                # Proceed anyway after timeout so a small model is not starved indefinitely.
                append_log(QUEUE_LOG, f'GPU wait timed out with {vram[0]} MiB free; attempting launch.')
                break
            if not interruptible_sleep(5, state):
                return False, 'paused'
            continue
        break
    if announced:
        append_log(QUEUE_LOG, 'Resources recovered; resuming task launch.')
    state.pop('waiting_reason', None)
    save(state)
    return True, ''


def dependency_failed_reason(task, tasks_state, producer_map):
    """Verify explicit dependencies and --teacher_path prerequisites."""
    for dep in task.get('depends_on', []):
        dep_status = tasks_state.get(dep, {}).get('status')
        if dep_status in {'permanent_failed', 'dependency_failed'}:
            return f'Prerequisite task {dep} failed ({dep_status}).'
        if dep_status != 'completed':
            return f'Prerequisite task {dep} not completed ({dep_status}).'
    teacher_path = extract_arg(task.get('args', []), '--teacher_path')
    if teacher_path:
        resolved = str(Path(teacher_path).resolve())
        producer = producer_map.get(resolved)
        if producer:
            prod_status = tasks_state.get(producer, {}).get('status')
            if prod_status in {'permanent_failed', 'dependency_failed'}:
                return f'Teacher task {producer} failed ({prod_status}).'
        if not Path(teacher_path).exists():
            return f'Missing teacher checkpoint: {teacher_path}'
    return None


def resolve_entry_script(task):
    entry = task.get('entry_point') or task.get('entry') or 'src/main.py'
    path = Path(entry)
    return path if path.is_absolute() else (ROOT / path)


def resolve_task_configuration(task, plan, tasks_state):
    """Choose tuned parameters on validation data before another seed starts."""
    group_name = task.get('resolve_configuration_from')
    if not group_name:
        return task, None
    group = plan['selection_groups'][group_name]
    if group.get('phase') != 'validation':
        raise ValueError('Parameter selection must use validation metrics.')
    by_name = {entry['name']: entry for entry in plan['tasks']}
    candidates = []
    for name in group['candidate_tasks']:
        if tasks_state.get(name, {}).get('status') != 'completed':
            raise ValueError('Tuning candidate has not completed: ' + name)
        result = read_json(ROOT / 'runs' / name / 'best.results.json', {})
        score = float(result['validation'][group['metric']])
        if result.get('debug') or not math.isfinite(score):
            raise ValueError('Invalid tuning result: ' + name)
        candidates.append((name, score))
    # Python max preserves the first candidate on ties; test metrics are unused.
    winner, score = max(candidates, key=lambda entry: entry[1])
    resolved = {**task, 'args': list(task['args'])}
    winning_args = by_name[winner]['args']
    for flag in group['override_args']:
        value = extract_arg(winning_args, flag)
        if value is None:
            raise ValueError('Selected configuration is missing ' + flag)
        if flag in resolved['args']:
            resolved['args'][resolved['args'].index(flag) + 1] = value
        else:
            resolved['args'].extend([flag, value])
    selection = {'group': group_name, 'winner': winner, 'metric': group['metric'],
                 'validation_score': score, 'candidates': dict(candidates)}
    return resolved, selection


def run_task_with_retries(task, task_state, state):
    """Execute one task, resuming from last checkpoint and retrying transient errors."""
    folder = ROOT / 'runs' / task['name']
    folder.mkdir(parents=True, exist_ok=True)
    entry_script = resolve_entry_script(task)
    command = [
        str(PYTHON), '-u', str(entry_script), *task['args'],
        '--model_path', str(folder / 'best.pt'),
        '--log_file', str(folder / 'training.log'),
        '--control_file', str(ROOT / '实验控制.json'),
        '--resume', '1',
    ]
    gpu_arg = extract_arg(task.get('args', []), '--gpu') or ''
    min_vram_mb = DEFAULT_MIN_VRAM_MB
    retries = int(task_state.get('retry_count', 0))

    while True:
        if effective_control()['action'] != 'run':
            state.update(status='paused', current_task=task['name'])
            save(state)
            return 'paused'
        if not wait_for_worker_clear(state):
            if effective_control()['action'] != 'run':
                state.update(status='paused', current_task=task['name'])
                save(state)
                return 'paused'
            append_log(QUEUE_LOG, f'Worker lock remained active before {task["name"]}; rechecking instead of pausing.')
            if not interruptible_sleep(10, state):
                state.update(status='paused', current_task=task['name'])
                save(state)
                return 'paused'
            continue
        ok, wait_msg = wait_for_resources(state, gpu_arg, min_vram_mb)
        if not ok:
            if wait_msg == 'paused':
                state.update(status='paused', current_task=task['name'])
                save(state)
                return 'paused'
            task_state.update(status='permanent_failed', error=wait_msg, finished_at=now())
            save(state)
            return 'failed'

        epochs_before = completed_epochs(folder)
        task_state.update(
            status='running',
            started_at=now(),
            command=command,
            attempts=task_state.get('attempts', 0) + 1,
            run_dir=str(folder),
        )
        task_state.pop('error', None)
        state.update(status='running', current_task=task['name'])
        save(state)
        append_log(QUEUE_LOG, f"Starting task {task['name']} (attempt {task_state['attempts']}).")

        with (folder / 'console.log').open('a', encoding='utf-8') as output:
            child = subprocess.Popen(
                command,
                cwd=ROOT / 'src',
                stdout=output,
                stderr=subprocess.STDOUT,
                env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                     'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'},
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            state['child_pid'] = child.pid
            save(state)
            code, monitor_reason = monitor_child_process(child, folder, gpu_arg, task['name'])
        state.pop('child_pid', None)

        if code == 75 and monitor_reason == 'exited':
            control = effective_control()
            if control['action'] != 'run':
                task_state.update(status='interrupted', return_code=code)
                state['status'] = 'paused'
                save(state)
                append_log(QUEUE_LOG, f"Task {task['name']} paused cleanly at checkpoint (code=75).")
                return 'paused'
            append_log(QUEUE_LOG, f"Task {task['name']} exited 75, but control is already run; resuming immediately.")
            continue

        result_path = folder / 'best.results.json'
        if code == 0 and monitor_reason == 'exited' and result_path.exists():
            task_state.pop('retry_count', None)
            task_state.pop('last_log_tail', None)
            task_state.update(status='completed', return_code=0, finished_at=now(), result=str(result_path))
            save(state)
            append_log(QUEUE_LOG, f"Completed task {task['name']}.")
            return 'completed'

        log_tail = tail_lines(folder / 'console.log') or tail_lines(folder / 'training.log')
        if monitor_reason == 'hung_after_wake':
            is_permanent, summary = False, 'Worker hung after system sleep/wake'
        elif monitor_reason == 'stalled':
            is_permanent, summary = False, 'Worker stalled without progress'
        elif code == 0 and not result_path.exists():
            is_permanent, summary = False, 'Missing final result file after exit 0'
        else:
            is_permanent, summary = classify_failure(code, log_tail)

        epochs_after = completed_epochs(folder)
        if not is_permanent and epochs_after > epochs_before:
            retries = 0
            delay = min(15, RETRY_BACKOFFS[0]) if RETRY_BACKOFFS else 0
            append_log(
                QUEUE_LOG,
                f"Task {task['name']} advanced to epoch {epochs_after} before interruption ({summary}); resetting retry counter."
            )
        else:
            retries += 1
            delay = RETRY_BACKOFFS[min(retries - 1, len(RETRY_BACKOFFS) - 1)] if RETRY_BACKOFFS else 0

        task_state.update(
            return_code=code,
            retry_count=retries,
            last_error=summary,
            last_log_tail=log_tail[-1000:],
        )
        append_log(QUEUE_LOG, f"Task {task['name']} interrupted/failed ({summary}); retry {retries}/{MAX_RETRIES}.")

        if is_permanent or retries > MAX_RETRIES:
            task_state.update(status='permanent_failed', error=summary, finished_at=now())
            save(state)
            append_log(QUEUE_LOG, f"Task {task['name']} marked permanent_failed; continuing remaining queue.")
            return 'failed'

        task_state['status'] = 'retrying'
        save(state)
        if 'out of memory' in summary.lower() or 'cuda' in summary.lower() or monitor_reason != 'exited':
            min_vram_mb = OOM_RECOVERY_VRAM_MB
        append_log(QUEUE_LOG, f"Waiting {delay}s before retrying {task['name']}.")
        if not interruptible_sleep(delay, state):
            task_state['status'] = 'interrupted'
            state['status'] = 'paused'
            save(state)
            return 'paused'


def execute_queue():
    state = read_json(STATE, {'tasks': {}})
    if state.get('status') == 'running' and not worker_running():
        append_log(QUEUE_LOG, 'Recovering stale running queue state after unexpected exit.')
    state.update(status='running', pid=os.getpid())
    state.pop('last_exception', None)
    save(state)

    skip_statuses = {'completed', 'permanent_failed', 'dependency_failed', 'deadline_deferred'}

    while True:
        plan = read_json(PLAN, {'tasks': []})
        tasks = plan.get('tasks', [])
        producer_map = {
            str((ROOT / 'runs' / t['name'] / 'best.pt').resolve()): t['name']
            for t in tasks
        }
        ran_any = False

        for task in tasks:
            tasks_state = state.setdefault('tasks', {})
            task_state = tasks_state.setdefault(task['name'], {'status': 'pending'})
            if task_state.get('status') in skip_statuses:
                continue
            if effective_control()['action'] != 'run':
                state.update(status='paused', current_task=task['name'])
                save(state)
                append_log(QUEUE_LOG, f"Queue paused before starting {task['name']}.")
                return 0
            if task_past_deadline(task):
                cutoff = task.get('latest_start_before')
                task_state.update(
                    status='deadline_deferred',
                    error=f'Skipped to preserve pre-deadline buffer (cutoff={cutoff}).',
                    finished_at=now(),
                )
                save(state)
                append_log(QUEUE_LOG, f"Skipping {task['name']}: past buffer cutoff {cutoff}.")
                continue

            dep_reason = dependency_failed_reason(task, tasks_state, producer_map)
            if dep_reason:
                task_state.update(status='dependency_failed', error=dep_reason, finished_at=now())
                save(state)
                append_log(QUEUE_LOG, f"Skipping {task['name']}: {dep_reason}")
                continue

            try:
                resolved_task, selection = resolve_task_configuration(task, plan, tasks_state)
            except (KeyError, TypeError, ValueError) as exc:
                task_state.update(status='permanent_failed', error=str(exc), finished_at=now())
                save(state)
                append_log(QUEUE_LOG, f"Cannot resolve parameters for {task['name']}: {exc}")
                continue
            if selection is not None:
                task_state['parameter_selection'] = selection
                save(state)
            ran_any = True
            outcome = run_task_with_retries(resolved_task, task_state, state)
            if outcome == 'paused':
                return 0

        if not ran_any:
            break

    plan = read_json(PLAN, {'tasks': []})
    tasks = plan.get('tasks', [])
    tasks_state = state.get('tasks', {})
    any_failed = any(
        tasks_state.get(t['name'], {}).get('status') in {'permanent_failed', 'dependency_failed'}
        for t in tasks
    )
    state.update(status='batch_completed_with_failures' if any_failed else 'batch_completed')
    state.pop('current_task', None)
    state.pop('waiting_reason', None)
    save(state)
    append_log(QUEUE_LOG, f"Queue finished with status={state['status']}.")
    return 0


def main():
    lock = acquire_queue()
    if lock is None:
        return 0
    set_keep_awake(True)
    append_log(QUEUE_LOG, f'Queue process started (pid={os.getpid()}).')
    try:
        return execute_queue()
    except Exception as exc:
        trace = traceback.format_exc()
        append_log(QUEUE_LOG, f'Unhandled queue exception: {exc}\n{trace}')
        state = read_json(STATE, {'tasks': {}})
        state['status'] = 'crashed'
        state['last_exception'] = repr(exc)
        save(state)
        return 1
    finally:
        set_keep_awake(False)
        release_lock(lock)


if __name__ == '__main__':
    raise SystemExit(main())
