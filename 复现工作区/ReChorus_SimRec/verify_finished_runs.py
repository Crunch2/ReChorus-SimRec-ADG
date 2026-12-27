"""Audit completed formal runs without changing training or queue state.

Run from any directory: python verify_finished_runs.py
Only reports/finished_runs_verification.json is written. Checkpoints are loaded
on CPU, and their optimizer/RNG audit is reused only for unchanged file inputs.
Every invocation rechecks result, history, best-model and recorded material SHA.
"""

from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

from queue_runtime import ROOT, PLAN, STATE, read_json, write_json


REPORT = ROOT / 'reports/finished_runs_verification.json'
CACHE_VERSION = 1
HISTORICAL_MAIN_SHA = 'f9aaf839c96399b349f0e7be5b993f519ed02ca394cbb740ffeab25c9dcb0817'
POST_COMPLETION_MAIN_SHA = '2eb7f0224ed518812b2e64ed6052e95d8ec342359c8b360ae70a084d6ad14bf3'
LEGACY_TASKS = {
    f'faithful_teacher_{dataset}_s42' for dataset in ('grocery', 'ml1m')
} | {
    f'faithful_student_{dataset}_s{seed}'
    for dataset in ('grocery', 'ml1m') for seed in range(42, 47)
} | {
    f'faithful_{model}_{dataset}_s{seed}'
    for model in ('buir', 'directau') for dataset in ('grocery', 'ml1m')
    for seed in range(42, 45)
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve_source(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / 'src' / path).resolve()


def fingerprint(path):
    stat = Path(path).stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


class Inputs:
    def __init__(self):
        self.hashes = {}
        self.csv_counts = {}

    def sha256(self, path):
        path = Path(path).resolve()
        identity = fingerprint(path)
        key = (str(path), identity['size'], identity['mtime_ns'])
        if key not in self.hashes:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            require(identity == fingerprint(path), 'File changed while hashing: ' + str(path))
            self.hashes[key] = digest.hexdigest()
        return self.hashes[key]

    def training_count(self, result, configuration):
        statistics = result.get('data_statistics')
        if statistics is not None:
            count = statistics['interactions']['train']
            require(isinstance(count, int) and count > 0, 'Invalid recorded training interaction count.')
            return count, 'result.data_statistics.interactions.train'
        path = resolve_source(configuration['path']) / configuration['dataset'] / 'train.csv'
        delimiter = configuration.get('sep', '\t')
        delimiter = {'\\t': '\t', '\\x09': '\t'}.get(delimiter, delimiter)
        key = (str(path), self.sha256(path), delimiter)
        if key not in self.csv_counts:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                rows = csv.reader(stream, delimiter=delimiter)
                header = next(rows)
                require('user_id' in header and 'item_id' in header, 'Unexpected train.csv header.')
                self.csv_counts[key] = sum(1 for row in rows if row)
        require(self.csv_counts[key] > 0, 'Empty training CSV.')
        return self.csv_counts[key], str(path)


def finite_values(values, description):
    require(isinstance(values, dict) and bool(values), 'Missing metrics: ' + description)
    for key, value in values.items():
        require(isinstance(value, (int, float)) and math.isfinite(value),
                'Non-finite metric: ' + description + '/' + key)


def checkpoint_audit(path, history, configuration, expected_steps, identity, previous):
    cached = previous.get('checkpoint_audit', {})
    if cached.get('cache_version') == CACHE_VERSION and cached.get('input_identity') == identity:
        return {**cached, 'verification_mode': 'cached_unchanged_checkpoint_inputs'}
    # Prevent accidental CUDA allocation in this auditing process. No CUDA API
    # is called, and tensors are explicitly mapped to CPU during loading.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(2)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    required = {'model', 'optimizer', 'epoch', 'history', 'configuration',
                'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng'}
    require(required.issubset(checkpoint), 'Checkpoint lacks optimizer/history/RNG fields.')
    require(checkpoint['epoch'] == len(history), 'Last checkpoint epoch differs from history.')
    require(checkpoint['history'] == history, 'Last checkpoint and JSON history differ.')
    require(checkpoint['configuration'] == configuration, 'Checkpoint and result configurations differ.')
    require(bool(checkpoint['model']), 'Empty model state in checkpoint.')
    require(checkpoint['python_rng'] is not None and checkpoint['numpy_rng'] is not None,
            'Missing Python/NumPy RNG state.')
    require(torch.is_tensor(checkpoint['torch_rng']) and checkpoint['torch_rng'].numel() > 0,
            'Missing Torch RNG state.')
    if str(configuration.get('device', '')).startswith('cuda'):
        require(bool(checkpoint['cuda_rng']) and all(torch.is_tensor(v) and v.numel() > 0
                                                   for v in checkpoint['cuda_rng']),
                'CUDA training checkpoint lacks CUDA RNG state.')
    steps = []
    for state in checkpoint['optimizer']['state'].values():
        if 'step' in state:
            value = state['step']
            value = float(value.item()) if torch.is_tensor(value) else float(value)
            require(math.isfinite(value) and value.is_integer(), 'Invalid optimizer step.')
            steps.append(int(value))
    require(bool(steps), 'Optimizer state has no update steps.')
    require(max(steps) == expected_steps, 'Maximum Adam step does not match complete data epochs: '
            + str(max(steps)) + ' != ' + str(expected_steps))
    require(fingerprint(path) == identity['last_checkpoint'], 'Checkpoint changed during CPU audit.')
    return {'cache_version': CACHE_VERSION, 'input_identity': identity,
            'verification_mode': 'cpu_checkpoint_loaded', 'epoch': checkpoint['epoch'],
            'model_optimizer_and_rng_fields': 'passed', 'configuration_and_history_match': True,
            'expected_optimizer_steps': expected_steps,
            'optimizer_step_distribution': dict(sorted(Counter(steps).items())),
            'maximum_optimizer_step_matches': True}


def audit(task, recorded, inputs, previous):
    name = task['name']
    folder = ROOT / 'runs' / name
    result_path = Path(recorded.get('result') or folder / 'best.results.json')
    result = read_json(result_path, None)
    require(isinstance(result, dict), 'Missing or invalid final result JSON.')
    if result.get('debug'):
        return {'task': name, 'status': 'skipped_debug', 'reason': 'Debug run is excluded from formal audits.'}
    configuration = result['configuration']
    require(configuration.get('max_batches', 0) == 0, 'Formal result contains a training batch cap.')
    require(result['dataset'] == configuration['dataset'], 'Result/configuration dataset mismatch.')
    require(result['seed'] == configuration['random_seed'], 'Result/configuration seed mismatch.')
    entry = task.get('entry_point', 'src/main.py')
    native = Path(entry).name == 'matrix_main.py'
    if native:
        require(result.get('framework') == 'ReChorus1.0' and result.get('entry_point') == 'matrix_main.py',
                'Matrix run lacks native ReChorus entry provenance.')
    best = folder / 'best.pt'
    history_path = folder / 'best.last.json'
    last = folder / 'best.last.pt'
    history = read_json(history_path, None)
    require(isinstance(history, list) and bool(history), 'Missing complete-epoch history.')
    epochs = int(configuration['epoch'])
    require(len(history) == epochs, 'History length differs from configured complete-epoch budget.')
    require([row['epoch'] for row in history] == list(range(1, epochs + 1)),
            'Epoch history is not contiguous from one to the full budget.')
    for row in history:
        require(math.isfinite(row['loss']) and math.isfinite(row['train_seconds'])
                and row['train_seconds'] >= 0, 'Non-finite epoch loss/time.')
        finite_values(row['dev'], 'epoch ' + str(row['epoch']))
    finite_values(result['validation'], 'final validation')
    finite_values(result['test'], 'final test')
    metric = result['main_metric']
    require(metric == configuration['main_metric'], 'Selection metric differs from configuration.')
    first_best = max(history, key=lambda row: row['dev'][metric])['epoch']
    require(first_best == result['best_epoch'], 'Selected epoch is not the first validation maximum.')
    require(inputs.sha256(best) == result['checkpoint_sha256'], 'Best checkpoint SHA256 mismatch.')
    warnings, differences = [], []
    materials = configuration.get('material_hashes', {})
    require(isinstance(materials, dict) and bool(materials), 'Missing training material hashes.')
    resolved = {resolve_source(path): expected for path, expected in materials.items()}
    for path, expected in resolved.items():
        observed = inputs.sha256(path)
        if observed != expected:
            known_history = (name in LEGACY_TASKS and path == (ROOT / 'src/main.py').resolve()
                             and expected == HISTORICAL_MAIN_SHA and observed == POST_COMPLETION_MAIN_SHA)
            require(known_history, 'Recorded material SHA256 mismatch: ' + str(path))
            differences.append({'path': str(path), 'training_record_sha256': expected,
                                'observed_current_sha256': observed})
            warnings.append('historical_source_warning: recorded main.py differs from the known '
                            'post-completion provenance update; historical hash is not a current hash match.')
    if native:
        reader, runner, model = configuration['reader'], configuration['runner'], configuration['model_name']
        required = ['matrix_main.py', 'models/BaseModel.py', 'helpers/BaseReader.py',
                    'helpers/BaseRunner.py', 'helpers/MatrixRunner.py', 'utils/utils.py',
                    f'helpers/{reader}.py', f'helpers/{runner}.py', f'models/general/{model}.py']
        for relative in required:
            require((ROOT / 'src' / relative).resolve() in resolved, 'Native source hash absent: ' + relative)
    elif name in LEGACY_TASKS:
        if (ROOT / 'src/helpers/BaseReader.py').resolve() not in resolved:
            warnings.append('historical_source_warning: BaseReader hash was not recorded during training.')
        if result['model'] == 'BUIR' and (ROOT / 'src/helpers/BUIRRunner.py').resolve() not in resolved:
            warnings.append('historical_source_warning: actual BUIRRunner hash was not recorded during training.')
    teacher = configuration.get('teacher_path')
    if teacher:
        teacher = resolve_source(teacher)
        require(teacher in resolved, 'Teacher checkpoint hash was not recorded.')
        require(inputs.sha256(teacher) == resolved[teacher], 'Teacher checkpoint SHA256 mismatch.')
    if recorded.get('return_code') not in (None, 0):
        require(name in LEGACY_TASKS and recorded['return_code'] == 75,
                'Completed task has an unexpected process return code.')
        warnings.append('historical_pause_return_code: state retains 75, but final result and full checkpoint are verified.')
    training_count, count_source = inputs.training_count(result, configuration)
    expected_steps = epochs * math.ceil(training_count / int(configuration['batch_size']))
    identity = {'last_checkpoint': fingerprint(last), 'result_sha256': inputs.sha256(result_path),
                'history_sha256': inputs.sha256(history_path), 'expected_optimizer_steps': expected_steps}
    checkpoint = checkpoint_audit(last, history, configuration, expected_steps, identity, previous)
    if len(checkpoint['optimizer_step_distribution']) > 1:
        warnings.append('Optimizer parameters have different step counts; distribution is recorded, maximum matches full epochs.')
    return {'task': name, 'status': 'passed_with_provenance_warnings' if warnings else 'passed',
            'model': result['model'], 'dataset': result['dataset'], 'seed': result['seed'],
            'epochs': epochs, 'best_epoch': first_best, 'main_metric': metric,
            'test': result['test'], 'training_hours': sum(row['train_seconds'] for row in history) / 3600,
            'training_interactions': training_count, 'training_count_source': count_source,
            'checkpoint_sha256_matches': True, 'recorded_material_count': len(materials),
            'all_recorded_material_hashes_current': not differences,
            'post_completion_source_differences': differences, 'teacher_hash_matches': True if teacher else None,
            'checkpoint_audit': checkpoint, 'warnings': warnings, 'errors': []}


def main():
    plan, state = read_json(PLAN, None), read_json(STATE, None)
    require(isinstance(plan, dict) and isinstance(state, dict), 'Missing plan or queue state.')
    previous_report = read_json(REPORT, {})
    previous = {row['task']: row for row in previous_report.get('runs', [])}
    inputs, rows = Inputs(), []
    counts = Counter()
    for task in plan['tasks']:
        recorded = state.get('tasks', {}).get(task['name'], {})
        counts[recorded.get('status', 'pending')] += 1
        if recorded.get('status') != 'completed':
            continue
        try:
            rows.append(audit(task, recorded, inputs, previous.get(task['name'], {})))
        except Exception as exc:
            rows.append({'task': task['name'], 'status': 'failed',
                         'warnings': [], 'errors': [type(exc).__name__ + ': ' + str(exc)]})
    failures = [row for row in rows if row['status'] == 'failed']
    warnings = [row for row in rows if row.get('warnings')]
    result = {'updated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
              'status': 'failed' if failures else 'passed_with_provenance_warnings' if warnings else 'passed',
              'scope': 'Completed, non-debug tasks from the plan/state snapshot; auditing never changes original evidence or queue state.',
              'device': 'cpu', 'queue_snapshot': {'status': state.get('status'),
                    'current_task': state.get('current_task'), 'counts': dict(counts)},
              'completed_tasks_seen': counts['completed'],
              'formal_runs_passed': sum(row['status'].startswith('passed') for row in rows),
              'debug_runs_excluded': sum(row['status'] == 'skipped_debug' for row in rows),
              'failed_runs': len(failures), 'runs_with_warnings': len(warnings),
              'checkpoint_cpu_loads': sum(row.get('checkpoint_audit', {}).get('verification_mode') == 'cpu_checkpoint_loaded' for row in rows),
              'checkpoint_audits_reused': sum(row.get('checkpoint_audit', {}).get('verification_mode') == 'cached_unchanged_checkpoint_inputs' for row in rows),
              'unique_file_hashes_computed': len(inputs.hashes), 'failures': failures, 'runs': rows}
    write_json(REPORT, result)
    print(json.dumps({key: result[key] for key in ['status', 'completed_tasks_seen', 'formal_runs_passed',
          'failed_runs', 'runs_with_warnings', 'checkpoint_cpu_loads', 'checkpoint_audits_reused']}, ensure_ascii=False))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
