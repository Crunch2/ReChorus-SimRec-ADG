# -*- coding: UTF-8 -*-
"""Pause safely, resume, or inspect the isolated SimRecADG experiment queue."""

import argparse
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
PYTHON = ROOT.parent.parent / '.venvs' / 'simrec310' / 'Scripts' / 'python.exe'
PYTHONW = ROOT.parent.parent / '.venvs' / 'simrec310' / 'Scripts' / 'pythonw.exe'
PLAN = QUEUE_DIR / 'adg_plan.json'
CONTROL = QUEUE_DIR / 'adg_control.json'
STATE = QUEUE_DIR / 'adg_state.json'
RUNNER = QUEUE_DIR / 'adg_runner.py'
QUEUE_LOCK = QUEUE_DIR / 'queue.lock'
WORKER_LOCK = QUEUE_DIR / 'worker.lock'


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


def lock_held(path):
    path = Path(path)
    if not path.exists():
        return False
    with path.open('a+b') as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def latest_epoch(run_dir):
    history = read_json(Path(run_dir) / 'best.last.json', [])
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        return int(history[-1].get('epoch', len(history)))
    return 0


def runnable_count(plan, state):
    tasks_state = state.get('tasks', {})
    count = 0
    for task in plan.get('tasks', []):
        name = task['name']
        res_file = ROOT / 'runs' / name / 'best.results.json'
        if tasks_state.get(name, {}).get('status') == 'completed' and res_file.is_file():
            continue
        count += 1
    return count


def print_status():
    plan = read_json(PLAN, {'tasks': []})
    state = read_json(STATE, {'status': 'paused', 'current_task': None, 'tasks': {}})
    ctrl = read_json(CONTROL, {'action': 'pause'})
    q_running = lock_held(QUEUE_LOCK)
    w_running = lock_held(WORKER_LOCK)

    tasks = plan.get('tasks', [])
    tasks_state = state.get('tasks', {})
    done = sum(
        1 for t in tasks
        if tasks_state.get(t['name'], {}).get('status') == 'completed'
        and (ROOT / 'runs' / t['name'] / 'best.results.json').is_file()
    )

    print('后台进程正在运行' if (q_running or w_running) else '后台进程已退出')
    print(f"控制指令 {ctrl.get('action', 'pause')}（来源 {ctrl.get('source', 'unknown')}）")
    print(f"队列状态 {state.get('status', 'paused')}")
    print(f'任务进度 {done}/{len(tasks)}')

    cur = state.get('current_task')
    if cur:
        ep = latest_epoch(ROOT / 'runs' / cur)
        print(f'当前任务 {cur}（已保存完整断点轮次：{ep}）')
    else:
        print('当前任务 无')

    print('\n任务列表：')
    for idx, task in enumerate(tasks, 1):
        name = task['name']
        run_dir = ROOT / 'runs' / name
        res_path = run_dir / 'best.results.json'
        st = tasks_state.get(name, {}).get('status', 'pending')
        if st == 'completed' and res_path.is_file():
            res = read_json(res_path, {})
            val_n = res.get('validation', {}).get('NDCG@20')
            tst_n = res.get('test', {}).get('NDCG@20')
            val_s = f'{val_n:.6f}' if isinstance(val_n, (int, float)) else '-'
            tst_s = f'{tst_n:.6f}' if isinstance(tst_n, (int, float)) else '-'
            print(f'  {idx}. {name} [completed] val_NDCG@20={val_s} test_NDCG@20={tst_s}')
        else:
            ep = latest_epoch(run_dir)
            ep_info = f' epoch={ep}' if ep else ''
            print(f'  {idx}. {name} [{st}]{ep_info}')


def cmd_pause():
    write_json(CONTROL, {
        'action': 'pause',
        'source': 'user',
        'requested_at': now_iso(),
        'reason': 'user_pause',
    })
    if lock_held(QUEUE_LOCK) or lock_held(WORKER_LOCK):
        print('已发出暂停指令，等待当前批次安全保存断点并退出（最多 120 秒）...', flush=True)
        deadline = time.monotonic() + 120
        while (lock_held(QUEUE_LOCK) or lock_held(WORKER_LOCK)) and time.monotonic() < deadline:
            time.sleep(1)
    if lock_held(QUEUE_LOCK) or lock_held(WORKER_LOCK):
        print('提示：后台进程仍在退出中，请稍后再次运行“SimRecADG - 查看进度.cmd”确认。')
    else:
        print('已安全暂停，现在可以关机。')
    print()
    print_status()


def cmd_resume():
    plan = read_json(PLAN, {'tasks': []})
    state = read_json(STATE, {'status': 'paused', 'current_task': None, 'tasks': {}})
    if runnable_count(plan, state) == 0:
        print('所有计划任务均已完成，无需启动后台进程。')
        print()
        print_status()
        return 0

    write_json(CONTROL, {
        'action': 'run',
        'source': 'user_resume',
        'requested_at': now_iso(),
    })

    if lock_held(QUEUE_LOCK):
        print('队列已在运行中，无需重复启动。')
    else:
        exe = str(PYTHONW if PYTHONW.exists() else PYTHON)
        flags = (
            getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
            | getattr(subprocess, 'DETACHED_PROCESS', 0)
            | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        )
        env = os.environ.copy()
        env['PYTHONUTF8'] = '1'
        subprocess.Popen(
            [exe, '-u', str(RUNNER)],
            cwd=str(QUEUE_DIR),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            env=env,
            creationflags=flags,
        )
        deadline = time.monotonic() + 5
        while not lock_held(QUEUE_LOCK) and time.monotonic() < deadline:
            time.sleep(0.2)
        if lock_held(QUEUE_LOCK):
            print('已启动 SimRecADG 后台队列。')
        else:
            print('提示：已发起启动请求，请稍后运行“SimRecADG - 查看进度.cmd”确认状态。')
    print()
    print_status()
    return 0


def main():
    parser = argparse.ArgumentParser(description='Control the isolated SimRecADG queue.')
    parser.add_argument('command', choices=('status', 'pause', 'resume'))
    args = parser.parse_args()
    if args.command == 'status':
        print_status()
        return 0
    if args.command == 'pause':
        cmd_pause()
        return 0
    return cmd_resume()


if __name__ == '__main__':
    raise SystemExit(main())
