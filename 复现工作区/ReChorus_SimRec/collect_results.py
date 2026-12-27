"""Collect exact final JSON results for completed corrected queue tasks."""
import csv
from queue_runtime import ROOT, STATE, PLAN, read_json


def main():
    rows = []
    state = read_json(STATE, {'tasks': {}})
    for task in read_json(PLAN, {'tasks': []})['tasks']:
        recorded = state.get('tasks', {}).get(task['name'], {})
        if recorded.get('status') != 'completed':
            continue
        result = read_json(recorded.get('result', ROOT / 'runs' / task['name'] / 'best.results.json'), {})
        if not result or result.get('debug'):
            continue
        rows.append({'task': task['name'], 'model': result['model'], 'dataset': result['dataset'],
                     'seed': result['seed'], 'selected_epoch': result['best_epoch'],
                     **result['test'], 'checkpoint_sha256': result['checkpoint_sha256']})
    fields = ['task', 'model', 'dataset', 'seed', 'selected_epoch']
    fields += [f'{metric}@{k}' for k in [5, 10, 20, 40, 50] for metric in ['HR', 'RECALL', 'Recall', 'NDCG']]
    fields += ['checkpoint_sha256']
    output = ROOT / 'reports' / 'assignment_results.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'已汇总修正版完整训练 {len(rows)} 项')


if __name__ == '__main__':
    main()
