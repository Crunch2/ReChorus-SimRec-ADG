# -*- coding: UTF-8 -*-
"""Audit and summarize all completed SimRecADG runs without altering training state."""

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
ADG_PLAN = ROOT / 'adg_queue' / 'adg_plan.json'
ADG_STATE = ROOT / 'adg_queue' / 'adg_state.json'
OUT_PATH = ROOT / 'reports' / 'adg_v2_summary.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def finite_dict(values):
    return isinstance(values, dict) and bool(values) and all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()
    )


def audit_task(name):
    folder = RUNS / name
    res_path = folder / 'best.results.json'
    best_path = folder / 'best.pt'
    last_path = folder / 'best.last.pt'
    hist_path = folder / 'best.last.json'
    if not all(p.is_file() for p in (res_path, best_path, last_path, hist_path)):
        raise FileNotFoundError(f'Missing output files for {name}')
    res = read_json(res_path)
    hist = read_json(hist_path)
    cfg = res['configuration']
    epochs = int(cfg['epoch'])
    if len(hist) != epochs or [r['epoch'] for r in hist] != list(range(1, epochs + 1)):
        raise ValueError(f'Invalid epoch history for {name}: len={len(hist)} expected={epochs}')
    if not finite_dict(res['validation']) or not finite_dict(res['test']):
        raise ValueError(f'Non-finite metrics for {name}')
    if sha256(best_path) != res['checkpoint_sha256']:
        raise ValueError(f'best.pt SHA256 mismatch for {name}')
    metric = res['main_metric']
    first_best = max(hist, key=lambda r: r['dev'][metric])['epoch']
    if first_best != res['best_epoch']:
        raise ValueError(f'best_epoch mismatch for {name}: {first_best} != {res["best_epoch"]}')

    sd_best = torch.load(best_path, map_location='cpu', weights_only=True)
    sd_last = torch.load(last_path, map_location='cpu', weights_only=False)['model']
    l1_best = float(sd_best['_l1_release_scale']) if '_l1_release_scale' in sd_best else None
    l1_last = float(sd_last['_l1_release_scale']) if '_l1_release_scale' in sd_last else None
    ug_best = float(sd_best['user_l1_gate'][1:].mean()) if 'user_l1_gate' in sd_best else None
    ig_best = float(sd_best['item_l1_gate'][1:].mean()) if 'item_l1_gate' in sd_best else None

    return {
        'task': name,
        'status': 'passed',
        'model': res['model'],
        'dataset': res['dataset'],
        'seed': res['seed'],
        'epochs': epochs,
        'best_epoch': res['best_epoch'],
        'main_metric': metric,
        'validation': res['validation'],
        'test': res['test'],
        'training_hours': sum(float(r['train_seconds']) for r in hist) / 3600.0,
        'checkpoint_sha256': res['checkpoint_sha256'],
        'l1_release_scale_best': l1_best,
        'l1_release_scale_last': l1_last,
        'user_gate_mean_best': ug_best,
        'item_gate_mean_best': ig_best,
        'hyperparameters': {
            k: cfg.get(k) for k in (
                'surpass_beta', 'teacher_val_score', 'l1_min_ratio',
                'l1_gate_min', 'frontier_ratio', 'frontier_pool',
                'smooth_kappa', 'gated_mlp', 'sphere_mode',
            )
        },
    }


def main():
    plan = read_json(ADG_PLAN)
    state = read_json(ADG_STATE)
    tasks = []
    failures = []
    for item in plan['tasks']:
        name = item['name']
        try:
            tasks.append(audit_task(name))
        except Exception as exc:
            failures.append({'task': name, 'error': f'{type(exc).__name__}: {exc}'})
    by_name = {t['task']: t for t in tasks}

    # Include the 3 Grocery pilots outside adg_plan.json if present for record.
    extra_pilots = {}
    for extra in ('pilot_simrecadg_grocery_s42',
                  'pilot_simrecadg_puregate_grocery_s42',
                  'pilot_simrecadg_sphere_grocery_s42'):
        if (RUNS / extra / 'best.results.json').is_file():
            extra_pilots[extra] = audit_task(extra)

    datasets = [
        ('Grocery_and_Gourmet_Food', 'faithful_student_grocery', 'adg_v2_grocery', 'grocery', 'HR@20'),
        ('ml-1m', 'faithful_student_ml1m', 'adg_v2_ml1m', 'ml1m', 'HR@20'),
        ('gowalla', 'core_student_gowalla', 'adg_v2_gowalla', 'gowalla', 'RECALL@20'),
        ('yelp', 'core_student_yelp', 'adg_v2_yelp', 'yelp', 'RECALL@20'),
        ('amazon', 'core_student_amazon', 'adg_v2_amazon', 'amazon', 'RECALL@20'),
    ]

    three_seed = []
    component_ablation = []
    for ds, base_pfx, v2_pfx, short, recall_key in datasets:
        base_n, base_r, v2_n, v2_r = [], [], [], []
        base_n40, v2_n40 = [], []
        for seed in (42, 43, 44):
            br = read_json(RUNS / f'{base_pfx}_s{seed}' / 'best.results.json')
            vr = by_name[f'{v2_pfx}_s{seed}']
            base_n.append(float(br['test']['NDCG@20']))
            base_r.append(float(br['test'][recall_key]))
            v2_n.append(float(vr['test']['NDCG@20']))
            v2_r.append(float(vr['test'][recall_key]))
        deltas_n = [v - b for v, b in zip(v2_n, base_n)]
        deltas_r = [v - b for v, b in zip(v2_r, base_r)]
        entry = {
            'dataset': ds,
            'seeds': [42, 43, 44],
            'n': 3,
            'primary_recall_metric': recall_key,
            'simrec_ndcg20': {'mean': statistics.mean(base_n), 'sd': statistics.stdev(base_n), 'values': base_n},
            'adg_v2_ndcg20': {'mean': statistics.mean(v2_n), 'sd': statistics.stdev(v2_n), 'values': v2_n},
            'ndcg20_delta_mean': statistics.mean(deltas_n),
            'ndcg20_relative_change_percent': (statistics.mean(v2_n) - statistics.mean(base_n)) / statistics.mean(base_n) * 100.0,
            'ndcg20_all_same_direction': all(d > 0 for d in deltas_n) or all(d < 0 for d in deltas_n),
            'simrec_recall_or_hr20': {'mean': statistics.mean(base_r), 'sd': statistics.stdev(base_r), 'values': base_r},
            'adg_v2_recall_or_hr20': {'mean': statistics.mean(v2_r), 'sd': statistics.stdev(v2_r), 'values': v2_r},
            'recall_or_hr20_relative_change_percent': (statistics.mean(v2_r) - statistics.mean(base_r)) / statistics.mean(base_r) * 100.0,
        }
        if 'NDCG@40' in by_name[f'{v2_pfx}_s42']['test']:
            b40 = [float(read_json(RUNS / f'{base_pfx}_s{s}' / 'best.results.json')['test']['NDCG@40']) for s in (42, 43, 44)]
            v40 = [float(by_name[f'{v2_pfx}_s{s}']['test']['NDCG@40']) for s in (42, 43, 44)]
            br40 = [float(read_json(RUNS / f'{base_pfx}_s{s}' / 'best.results.json')['test']['RECALL@40']) for s in (42, 43, 44)]
            vr40 = [float(by_name[f'{v2_pfx}_s{s}']['test']['RECALL@40']) for s in (42, 43, 44)]
            entry['simrec_ndcg40'] = {'mean': statistics.mean(b40), 'sd': statistics.stdev(b40)}
            entry['adg_v2_ndcg40'] = {'mean': statistics.mean(v40), 'sd': statistics.stdev(v40)}
            entry['simrec_recall40'] = {'mean': statistics.mean(br40), 'sd': statistics.stdev(br40)}
            entry['adg_v2_recall40'] = {'mean': statistics.mean(vr40), 'sd': statistics.stdev(vr40)}
        three_seed.append(entry)

        b42 = read_json(RUNS / f'{base_pfx}_s42' / 'best.results.json')
        bn = float(b42['test']['NDCG@20'])
        pg_name = f'pilot_simrecadg_puregate_{short}_s42'
        pg = by_name.get(pg_name) or extra_pilots.get(pg_name)
        variants = {
            'simrec': bn,
            'puregate': float(pg['test']['NDCG@20']) if pg else None,
            'only_surpass': float(by_name[f'adg_v2_only_surpass_{short}_s42']['test']['NDCG@20']),
            'only_frontier': float(by_name[f'adg_v2_only_frontier_{short}_s42']['test']['NDCG@20']),
            'full_v2': float(by_name[f'{v2_pfx}_s42']['test']['NDCG@20']),
        }
        rel = {k: ((v - bn) / bn * 100.0 if v is not None else None) for k, v in variants.items()}
        component_ablation.append({
            'dataset': ds,
            'seed': 42,
            'test_ndcg20': variants,
            'relative_change_percent_vs_simrec': rel,
            'full_v2_l1_release_scale_best': by_name[f'{v2_pfx}_s42']['l1_release_scale_best'],
            'full_v2_l1_release_scale_last': by_name[f'{v2_pfx}_s42']['l1_release_scale_last'],
        })

    out = {
        'updated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'status': 'failed' if failures else 'passed',
        'queue_status': state.get('status'),
        'planned_tasks': len(plan['tasks']),
        'passed_tasks': len(tasks),
        'failed_tasks': len(failures),
        'failures': failures,
        'total_training_hours_adg_queue': sum(t['training_hours'] for t in tasks),
        'three_seed_comparison': three_seed,
        'component_ablation_s42': component_ablation,
        'tasks': tasks,
        'extra_grocery_pilots': list(extra_pilots.values()),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'status': out['status'],
        'planned_tasks': out['planned_tasks'],
        'passed_tasks': out['passed_tasks'],
        'failed_tasks': out['failed_tasks'],
        'total_training_hours_adg_queue': round(out['total_training_hours_adg_queue'], 2),
        'output': str(OUT_PATH),
    }, ensure_ascii=False))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
