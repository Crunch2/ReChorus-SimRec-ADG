"""Offline local watchdog that keeps ReChorus reproduction running unless user-paused."""

import argparse
import os
from pathlib import Path
import time
import traceback

from queue_runtime import (
    ROOT,
    PLAN,
    STATE,
    QUEUE_LOG,
    WATCHDOG_LOG,
    WATCHDOG_PID,
    acquire_watchdog,
    append_log,
    effective_control,
    has_runnable_tasks,
    launch_detached,
    queue_running,
    read_json,
    release_lock,
    set_keep_awake,
    watchdog_running,
    worker_running,
)

POLL_SECONDS = 8
LEASE_POLL_SECONDS = 4
WAKE_JUMP_SECONDS = 45.0
RESTART_BACKOFFS = [5, 15, 30, 60, 120]


def write_pid():
    try:
        WATCHDOG_PID.write_text(str(os.getpid()), encoding='utf-8')
    except OSError:
        pass


def clear_pid():
    try:
        if WATCHDOG_PID.exists() and WATCHDOG_PID.read_text(encoding='utf-8').strip() == str(os.getpid()):
            WATCHDOG_PID.unlink()
    except OSError:
        pass


def run_daemon():
    lock = acquire_watchdog()
    if lock is None:
        return 0
    write_pid()
    append_log(WATCHDOG_LOG, f'Watchdog daemon started (pid={os.getpid()}).')
    rapid_restarts = 0
    prev_wall = time.time()
    post_wake_until = 0.0
    orphan_announced = False
    try:
        while True:
            wall_now = time.time()
            wall_gap = wall_now - prev_wall
            prev_wall = wall_now
            if wall_gap > POLL_SECONDS + WAKE_JUMP_SECONDS:
                append_log(WATCHDOG_LOG, f'Detected system wake jump (+{int(wall_gap)}s); checking queue health.')
                post_wake_until = time.monotonic() + 60.0
                rapid_restarts = 0

            control = effective_control()
            if control.get('action') == 'pause':
                set_keep_awake(False)
                if not control.get('expires_at'):
                    append_log(WATCHDOG_LOG, f"Persistent pause ({control.get('source', 'manual')}); watchdog exiting.")
                    return 0
                time.sleep(LEASE_POLL_SECONDS)
                continue

            plan = read_json(PLAN, {'tasks': []})
            state = read_json(STATE, {'tasks': {}})
            if not has_runnable_tasks(plan, state):
                set_keep_awake(False)
                append_log(WATCHDOG_LOG, 'No runnable tasks left in 实验计划.json; watchdog exiting.')
                return 0

            set_keep_awake(True)
            sleep_interval = LEASE_POLL_SECONDS if time.monotonic() < post_wake_until else POLL_SECONDS

            if queue_running():
                rapid_restarts = 0
                orphan_announced = False
                time.sleep(sleep_interval)
                continue

            if worker_running():
                if not orphan_announced:
                    append_log(WATCHDOG_LOG, 'Orphaned worker still active without queue; waiting.')
                    orphan_announced = True
                time.sleep(LEASE_POLL_SECONDS)
                continue
            orphan_announced = False

            append_log(WATCHDOG_LOG, 'Queue is not running while control=run; launching ReChorus_连续执行.py.')
            child = launch_detached(ROOT / 'ReChorus_连续执行.py', log_path=QUEUE_LOG, windowless_gui=False)
            started = False
            for _ in range(40):
                if queue_running():
                    started = True
                    break
                if child.poll() is not None:
                    break
                time.sleep(0.25)

            if started:
                rapid_restarts = 0
                append_log(WATCHDOG_LOG, f'Confirmed queue started (launcher_pid={child.pid}).')
                time.sleep(sleep_interval)
            else:
                delay = RESTART_BACKOFFS[min(rapid_restarts, len(RESTART_BACKOFFS) - 1)]
                rapid_restarts += 1
                append_log(WATCHDOG_LOG, f'Queue did not stay running (exit={child.poll()}); backing off {delay}s.')
                time.sleep(delay)
    except Exception as exc:
        append_log(WATCHDOG_LOG, f'Watchdog error: {exc}\n{traceback.format_exc()}')
        return 1
    finally:
        set_keep_awake(False)
        clear_pid()
        release_lock(lock)


def ensure_daemon():
    control = effective_control()
    if control.get('action') != 'run':
        return 0
    if not has_runnable_tasks():
        return 0
    if watchdog_running():
        return 0
    launch_detached(Path(__file__).resolve(), '--daemon', log_path=WATCHDOG_LOG, windowless_gui=True)
    for _ in range(20):
        if watchdog_running():
            return 0
        time.sleep(0.25)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--daemon', action='store_true', help='Run persistent watchdog loop.')
    group.add_argument('--ensure', action='store_true', help='Start watchdog daemon if needed and exit.')
    args = parser.parse_args()
    if args.daemon:
        return run_daemon()
    return ensure_daemon()


if __name__ == '__main__':
    raise SystemExit(main())
