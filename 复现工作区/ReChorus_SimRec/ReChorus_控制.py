"""Pause safely, resume with offline watchdog supervision, or inspect the ReChorus queue."""

import argparse
import base64
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import time
from xml.sax.saxutils import escape as xml_escape

from queue_runtime import (
    ROOT,
    PYTHONW,
    CONTROL,
    STATE,
    PLAN,
    QUEUE_LOG,
    WATCHDOG_LOG,
    WATCHDOG_TASK_NAME,
    append_log,
    effective_control,
    has_runnable_tasks,
    launch_detached,
    now_dt,
    now_iso,
    pause_remaining_seconds,
    queue_running,
    read_json,
    watchdog_running,
    worker_running,
    write_json,
)

DEFAULT_AGENT_LEASE_SECONDS = 300


def is_agent_env():
    if any(key.upper().startswith('CODEX') for key in os.environ):
        return True
    if 'codex' in os.environ.get('PATH', '').lower():
        return True
    try:
        return not sys.stdin.isatty()
    except Exception:
        return True


def set_action(action, source='cli', reason=None, ttl_seconds=None):
    payload = {
        'action': action,
        'source': source,
        'requested_at': now_iso(),
    }
    if reason:
        payload['reason'] = reason
    if action == 'pause' and ttl_seconds is not None and ttl_seconds > 0:
        payload['expires_at'] = (now_dt() + timedelta(seconds=int(ttl_seconds))).isoformat()
        payload['ttl_seconds'] = int(ttl_seconds)
    write_json(CONTROL, payload)
    return payload


def scheduled_task_state():
    """Return Windows Scheduled Task state string, or '未注册'."""
    try:
        query = subprocess.run(
            ['schtasks.exe', '/Query', '/TN', WATCHDOG_TASK_NAME],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=5, creationflags=subprocess.CREATE_NO_WINDOW
        )
        return '已注册' if query.returncode == 0 else '未注册'
    except (OSError, subprocess.SubprocessError):
        return '未知'


def scheduled_task_has_wake_triggers():
    """Verify the registered task includes sleep-wake event triggers and 2-minute polling."""
    try:
        query = subprocess.run(
            ['schtasks.exe', '/Query', '/TN', WATCHDOG_TASK_NAME, '/XML'],
            capture_output=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW
        )
        if query.returncode != 0 or not query.stdout:
            return False
        text = query.stdout.decode('utf-8', errors='replace').replace('\x00', '')
        if '<Task' not in text:
            text = query.stdout.decode('utf-16', errors='replace')
        return (
            '<EventTrigger>' in text
            and 'Microsoft-Windows-Power-Troubleshooter' in text
            and '<Interval>PT2M</Interval>' in text
            and '<StopAtDurationEnd>true</StopAtDurationEnd>' not in text
        )
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_scheduled_task(force=False):
    """Register the logon, wake-event, and 2-minute watchdog task via pythonw.exe."""
    if not force and scheduled_task_state() == '已注册' and scheduled_task_has_wake_triggers():
        return True, '已注册'
    pythonw = str(PYTHONW if PYTHONW.exists() else Path(sys.executable))
    script = str(ROOT / 'ReChorus_守护.py')
    domain = os.environ.get('USERDOMAIN', '')
    username = os.environ.get('USERNAME', '')
    user_id = f'{domain}\\{username}' if domain and username else username
    start_boundary = (now_dt() + timedelta(minutes=1)).isoformat(timespec='seconds')
    subscription = xml_escape(
        '<QueryList><Query Id="0" Path="System"><Select Path="System">'
        "*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] and (EventID=1)]] "
        "or *[System[Provider[@Name='Microsoft-Windows-Kernel-Power'] and (EventID=107 or EventID=507)]]"
        '</Select></Query></QueryList>'
    )
    task_xml = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        '  <RegistrationInfo>\n'
        '    <Description>Keep ReChorus SimRec offline reproduction running across sleep/wake unless user-paused.</Description>\n'
        '  </RegistrationInfo>\n'
        '  <Principals>\n'
        '    <Principal id="Author">\n'
        f'      <UserId>{xml_escape(user_id)}</UserId>\n'
        '      <LogonType>InteractiveToken</LogonType>\n'
        '    </Principal>\n'
        '  </Principals>\n'
        '  <Settings>\n'
        '    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n'
        '    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n'
        '    <ExecutionTimeLimit>PT2M</ExecutionTimeLimit>\n'
        '    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n'
        '    <StartWhenAvailable>true</StartWhenAvailable>\n'
        '  </Settings>\n'
        '  <Triggers>\n'
        '    <LogonTrigger>\n'
        '      <Delay>PT10S</Delay>\n'
        f'      <UserId>{xml_escape(user_id)}</UserId>\n'
        '    </LogonTrigger>\n'
        '    <EventTrigger>\n'
        '      <Enabled>true</Enabled>\n'
        '      <Delay>PT5S</Delay>\n'
        f'      <Subscription>{subscription}</Subscription>\n'
        '    </EventTrigger>\n'
        '    <TimeTrigger>\n'
        f'      <StartBoundary>{xml_escape(start_boundary)}</StartBoundary>\n'
        '      <Repetition>\n'
        '        <Interval>PT2M</Interval>\n'
        '        <StopAtDurationEnd>false</StopAtDurationEnd>\n'
        '      </Repetition>\n'
        '    </TimeTrigger>\n'
        '  </Triggers>\n'
        '  <Actions Context="Author">\n'
        '    <Exec>\n'
        f'      <Command>{xml_escape(pythonw)}</Command>\n'
        f'      <Arguments>-u &quot;{xml_escape(script)}&quot; --ensure</Arguments>\n'
        f'      <WorkingDirectory>{xml_escape(str(ROOT))}</WorkingDirectory>\n'
        '    </Exec>\n'
        '  </Actions>\n'
        '</Task>\n'
    )
    xml_b64 = base64.b64encode(task_xml.encode('utf-16le')).decode('ascii')
    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        f"$xml = [System.Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{xml_b64}')); "
        f"Register-ScheduledTask -TaskName '{WATCHDOG_TASK_NAME}' -Xml $xml -Force | Out-Null"
    )
    try:
        result = subprocess.run(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', ps_script],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=30, creationflags=subprocess.CREATE_NO_WINDOW
        )
        if result.returncode == 0:
            return True, '已注册'
        return False, (result.stderr or result.stdout or '').strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return False, repr(exc)


def ensure_watchdog_daemon():
    """Start ReChorus_守护.py --daemon via pythonw.exe if runnable work exists and control=run."""
    control = effective_control()
    if control.get('action') != 'run' or not has_runnable_tasks():
        return False
    if watchdog_running():
        return True
    launch_detached(ROOT / 'ReChorus_守护.py', '--daemon', log_path=WATCHDOG_LOG, windowless_gui=True)
    for _ in range(20):
        if watchdog_running():
            return True
        time.sleep(0.25)
    return watchdog_running()


def status():
    control = effective_control()
    state = read_json(STATE, {'status': 'idle', 'tasks': {}})
    plan = read_json(PLAN, {'tasks': []})
    counts = {}
    for task in plan.get('tasks', []):
        status_name = state.get('tasks', {}).get(task['name'], {}).get('status', 'pending')
        counts[status_name] = counts.get(status_name, 0) + 1
    print('后台进程' + ('运行中' if queue_running() else '已退出'))
    print('本地守护' + ('运行中' if watchdog_running() else '未运行') + f'（计划任务 {scheduled_task_state()}）')
    remaining = pause_remaining_seconds(control)
    ctrl_desc = control.get('action', 'run') + f"（来源 {control.get('source', 'unknown')}"
    if remaining is not None:
        ctrl_desc += f'，约 {remaining} 秒后自动恢复'
    ctrl_desc += '）'
    print('控制指令 ' + ctrl_desc)
    print('队列状态 ' + state.get('status', 'idle'))
    print('当前任务 ' + str(state.get('current_task') or '无'))
    if state.get('waiting_reason'):
        print('等待原因 ' + str(state.get('waiting_reason')))
    print('本批统计 ' + ', '.join(f'{key}={value}' for key, value in sorted(counts.items())))
    task = state.get('tasks', {}).get(state.get('current_task'), {})
    if task.get('run_dir'):
        history = read_json(Path(task['run_dir']) / 'best.last.json', [])
        print('最近完整断点 第 ' + str(history[-1]['epoch'] if history else 0) + ' 轮')
    print('完整指导书进度见 整改与剩余计划.md，本批完成数只反映已安排任务。')


def reset_non_completed_failures():
    """Clear previous permanent_failed / dependency_failed flags on explicit resume."""
    state = read_json(STATE, {'tasks': {}})
    tasks = state.get('tasks', {})
    changed = False
    for entry in tasks.values():
        if entry.get('status') in {'permanent_failed', 'dependency_failed', 'failed', 'retrying'}:
            entry['status'] = 'pending'
            entry.pop('retry_count', None)
            entry.pop('error', None)
            changed = True
    if changed:
        write_json(STATE, state)


def resume():
    set_action('run', source='user_resume')
    reset_non_completed_failures()
    ok_task, task_msg = ensure_scheduled_task()
    if not ok_task:
        append_log(WATCHDOG_LOG, f'Failed to register scheduled task: {task_msg}')
    ensure_watchdog_daemon()
    if queue_running():
        print('ReChorus 队列正在运行，本地守护已就绪。')
        status()
        return
    if worker_running():
        print('当前训练进程仍在运行，本地守护将在其结束后继续接管队列。')
        status()
        return
    child = launch_detached(ROOT / 'ReChorus_连续执行.py', log_path=QUEUE_LOG, windowless_gui=False)
    for _ in range(40):
        if queue_running():
            print('已确认 ReChorus 后台队列与本地守护启动，未完成实验从最近完整断点继续。')
            status()
            return
        if child.poll() is not None:
            break
        time.sleep(0.25)
    status()


def pause(user_manual=False, ttl_seconds=None, reason=None):
    if user_manual:
        source = 'user'
        effective_ttl = None
        effective_reason = reason or 'user_manual'
    elif ttl_seconds is not None:
        source = 'temporary' if ttl_seconds > 0 else 'cli'
        effective_ttl = ttl_seconds if ttl_seconds > 0 else None
        effective_reason = reason or ('temporary_pause' if ttl_seconds > 0 else 'cli_manual')
    elif is_agent_env():
        source = 'agent_lease'
        effective_ttl = DEFAULT_AGENT_LEASE_SECONDS
        effective_reason = reason or 'agent_temporary_pause'
    else:
        source = 'cli'
        effective_ttl = None
        effective_reason = reason or 'cli_manual'

    payload = set_action('pause', source=source, reason=effective_reason, ttl_seconds=effective_ttl)
    if payload.get('expires_at'):
        print(f"临时暂停已发出（{effective_ttl} 秒后若未恢复将由本地守护自动恢复）。", flush=True)
    else:
        print('正在等待训练保存并退出，请等到确认已暂停后再关机。', flush=True)
    deadline = time.monotonic() + 60
    while (queue_running() or worker_running()) and time.monotonic() < deadline:
        time.sleep(0.5)
    if queue_running() or worker_running():
        print('暂停指令已送达，训练还在退出，稍后再次查看进度确认。')
        return
    print('已确认 ReChorus 后台队列退出，断点已保留。')
    status()


def ensure_watchdog_cmd(force=False):
    ok_task, task_msg = ensure_scheduled_task(force=force)
    running = ensure_watchdog_daemon()
    print(f'计划任务={WATCHDOG_TASK_NAME} ({task_msg}), 本地守护={"运行中" if running else "未启动（可能处于人工暂停或无待跑任务）"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    pause_parser = subparsers.add_parser('pause', help='Pause background training cleanly at checkpoint.')
    pause_parser.add_argument('--user', action='store_true', help='Mark as explicit user manual pause (no auto-resume lease).')
    pause_parser.add_argument('--ttl', type=int, default=None, help='Optional temporary pause duration in seconds (0 = indefinite).')
    pause_parser.add_argument('--reason', default=None, help='Optional pause reason stored in 实验控制.json.')

    subparsers.add_parser('resume', help='Resume queue and start offline watchdog.')
    subparsers.add_parser('status', help='Show queue, watchdog, and checkpoint status.')
    ew_parser = subparsers.add_parser('ensure-watchdog', help='Register Windows task and start watchdog if runnable.')
    ew_parser.add_argument('--force', action='store_true', help='Force re-register the Windows Scheduled Task.')

    args = parser.parse_args()
    if args.command == 'pause':
        pause(user_manual=args.user, ttl_seconds=args.ttl, reason=args.reason)
    elif args.command == 'resume':
        resume()
    elif args.command == 'status':
        status()
    elif args.command == 'ensure-watchdog':
        ensure_watchdog_cmd(force=args.force)


if __name__ == '__main__':
    raise SystemExit(main())
