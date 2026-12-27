"""Summarize real completed ReChorus runs without mixing study configurations."""

from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics

from queue_runtime import ROOT, PLAN, STATE, read_json, write_json


def main():
    plan = read_json(PLAN, {'tasks': []})
    state = read_json(STATE, {'tasks': {}})
    groups = defaultdict(list)
    trained_seconds = 0.
    completed = []
    selected_candidates = {}
    candidate_groups = {}
    for group_name, group in plan.get('selection_groups', {}).items():
        for name in group['candidate_tasks']:
            candidate_groups[name] = group_name
        if all(state.get('tasks', {}).get(name, {}).get('status') == 'completed'
               for name in group['candidate_tasks']):
            selected_candidates[group_name] = max(
                group['candidate_tasks'], key=lambda name: read_json(
                    ROOT / 'runs' / name / 'best.results.json', {})['validation'][group['metric']])
    for task in plan['tasks']:
        recorded = state.get('tasks', {}).get(task['name'], {})
        if recorded.get('status') != 'completed':
            continue
        result = read_json(recorded.get('result', ROOT / 'runs' / task['name'] / 'best.results.json'), {})
        if not result or result.get('debug'):
            continue
        checkpoint = Path(recorded.get('run_dir', ROOT / 'runs' / task['name'])) / 'best.pt'
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != result['checkpoint_sha256']:
            raise ValueError('Checkpoint hash mismatch: ' + task['name'])
        configuration = result['configuration']
        ignored = {'gpu', 'device', 'random_seed', 'resume', 'control_file', 'model_path', 'log_file',
                   'verbose', 'load', 'regenerate', 'path', 'material_hashes',
                   'eval_batch_size', 'eval_item_chunk'}
        signature = {key: value for key, value in configuration.items() if key not in ignored}
        if 'paper_provenance' in signature:
            signature['paper_provenance'] = {key: value for key, value in signature['paper_provenance'].items()
                                             if key != 'seed'}
        # Retain algorithm/data revisions while allowing different teacher seeds.
        signature['source_and_data_hashes'] = {
            path: value for path, value in configuration.get('material_hashes', {}).items()
            if Path(path).suffix in {'.py', '.csv', '.pkl'}}
        studies = {member['study'] for member in task.get('memberships', [])}
        studies = studies or {task.get('study', 'main')}
        group_name = candidate_groups.get(task['name'])
        if group_name:
            group_meta = plan['selection_groups'][group_name]
            winner_study = group_meta.get('winner_study', 'paper_baseline')
            tuning_study = group_meta.get('tuning_study', 'baseline_tuning')
            studies.discard(winner_study)
            studies.add(tuning_study)
            if selected_candidates.get(group_name) == task['name']:
                studies.add(winner_study)
        for study in studies:
            study_signature = dict(signature)
            if study == 'own_pipeline':
                study_signature['teacher_path'] = 'native_teacher_with_matching_seed'
            key = result['model'], result['dataset'], study, json.dumps(study_signature, sort_keys=True)
            groups[key].append(result)
        history = read_json(checkpoint.with_suffix('.last.json'), [])
        trained_seconds += sum(row['train_seconds'] for row in history)
        completed.append(task['name'])
    summary = []
    for (model, dataset, study, signature), values in sorted(groups.items()):
        seeds = [value['seed'] for value in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError('Repeated seed within a study configuration.')
        metrics = {}
        for metric in values[0]['test']:
            numbers = [value['test'][metric] for value in values]
            metrics[metric] = {'mean': statistics.mean(numbers),
                               'sd': statistics.stdev(numbers) if len(numbers) > 1 else None}
        summary.append({'model': model, 'dataset': dataset, 'study': study, 'seeds': sorted(seeds),
                        'n': len(values), 'metrics': metrics, 'configuration': json.loads(signature),
                        'evaluation_resources': [{'seed': value['seed'],
                            'batch_size': value['configuration']['eval_batch_size'],
                            'item_chunk': value['configuration'].get('eval_item_chunk')}
                            for value in values]})
    logical_total = plan.get('logical_total', 387)
    unique_total = plan.get('unique_training_tasks', len(plan.get('tasks', [])))
    result = {'updated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
              'completed_training_runs': len(completed), 'current_executable_tasks': len(plan['tasks']),
              'logical_training_memberships': logical_total, 'queue_status': state.get('status'),
              'current_task': state.get('current_task'), 'training_hours': trained_seconds / 3600,
              'groups': summary}
    write_json(ROOT / 'reports' / 'summary_results.json', result)
    lines = ['# ReChorus 实际阶段进度', '', f"更新于 {result['updated_at']}。",
             f"修正版已完成 {len(completed)} 次训练，当前已排可执行任务 {len(plan['tasks'])} 项，"
             f'共 {logical_total} 个实验归属、去重后 {unique_total} 次训练。', '',
             f"当前队列 {state.get('status')}，任务 {state.get('current_task', '无')}。",
             f"已完成实验累计训练约 {trained_seconds / 3600:.2f} 小时，另有评价和写盘时间。", '',
             '| 数据集 | 模型 | 研究 | n | 测试NDCG@20均值 | 样本SD |', '|---|---|---|---:|---:|---:|']
    for group in summary:
        if group['study'] not in {'main', 'author_teacher_control', 'paper_baseline',
                                  'added_baseline', 'added_baseline_tuned', 'innovation',
                                  'supplemental_teacher', 'own_teacher', 'own_pipeline', 'mlp_bpr'}:
            continue
        value = group['metrics'].get('NDCG@20')
        if value:
            sd = '—' if value['sd'] is None else f"{value['sd']:.6f}"
            lines.append(f"| {group['dataset']} | {group['model']} | {group['study']} | {group['n']} | {value['mean']:.6f} | {sd} |")
    lines += ['', 'n表示当前已完成的同配置不同种子数，其他研究明细保存在summary_results.json。',
              '补充数据采用99负例协议；原三数据采用完整候选，跨协议指标不直接合并。',
              '核心基线按验证集选择配置，胜出seed42与对应seed43、44汇总；测试不参与选参。',
              '早期简化模型结果保存在archive，当前汇总采用修正版最终JSON与模型校验值。']
    (ROOT / 'reports' / '阶段进度.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'groups'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
