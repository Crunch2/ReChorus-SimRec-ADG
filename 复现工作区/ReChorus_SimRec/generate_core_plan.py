"""Build the bounded 45-day ReChorus plan without changing control or state.

Default output is a candidate file for inspection. The first 24 completed jobs
retain their exact names and command arguments. Only identical training
configurations with the same seed and teacher are reused across studies.
"""

import argparse
import ast
import copy
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
ORIGINAL_DATA = ('gowalla', 'yelp', 'amazon')
SEEDS = (42, 43, 44)
LOGICAL_COUNTS = {
    'main': 25, 'paper_baseline': 126, 'added_baseline': 30,
    'own_teacher': 9, 'own_pipeline': 9, 'mlp_bpr': 9,
    'supplemental_teacher': 2, 'ablation': 81, 'sample_size': 10,
    'capacity': 24, 'baseline_tuning': 24, 'weight_axis': 6,
    'joint_grid': 24, 'regularization': 8,
}


def literal_assignment(path, name):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets):
            # PRESETS uses dict(key=value), so accept only this literal form.
            expression = ast.Expression(node.value)
            return eval(compile(expression, str(path), 'eval'), {'__builtins__': {}, 'dict': dict})
    raise KeyError(name)


PRESETS = literal_assignment(WORKSPACE / '复现指导书/工具/run_experiment.py', 'PRESETS')
BASELINES = literal_assignment(WORKSPACE / '复现实验/生成实验计划.py', 'BASELINES')
VARIANTS = literal_assignment(WORKSPACE / '复现指导书/工具/run_experiment.py', 'VARIANTS')[1:]
SWITCHES = {
    'no_l1': ('softreg',), 'no_l2_user': ('l2_user',),
    'no_l2_item': ('l2_item',), 'no_l2': ('cdreg',),
    'no_l3_ui': ('l3_ui',), 'no_l3_uu': ('l3_uu',),
    'no_l3_ii': ('l3_ii',), 'no_l3': ('screg',),
    'no_adaptive': ('adaptive_eps',),
}


def flags(arguments):
    return dict(zip(arguments[::2], arguments[1::2]))


def default_initial_tasks():
    """Rebuild the 24 preserved supplemental tasks when no legacy plan file exists."""
    datasets = (('grocery', 'Grocery_and_Gourmet_Food'), ('ml1m', 'ml-1m'))
    tasks = []
    for tag, ds in datasets:
        tasks.append({
            'name': f'faithful_teacher_{tag}_s42',
            'args': [
                '--model_name', 'SimRecTeacher', '--dataset', ds, '--n_layers', '4',
                '--random_seed', '42', '--gpu', '0', '--emb_size', '32', '--epoch', '100',
                '--early_stop', '0', '--batch_size', '4096', '--eval_batch_size', '512',
                '--num_workers', '0', '--topk', '5,10,20,50', '--metric', 'NDCG,HR',
                '--main_metric', 'NDCG@20',
            ],
        })
    for seed in range(42, 47):
        for tag, ds in datasets:
            teacher_pt = str(ROOT / 'runs' / f'faithful_teacher_{tag}_s42' / 'best.pt')
            tasks.append({
                'name': f'faithful_student_{tag}_s{seed}',
                'args': [
                    '--model_name', 'SimRec', '--dataset', ds, '--n_layers', '4',
                    '--random_seed', str(seed), '--teacher_path', teacher_pt,
                    '--distill_batch', '100000', '--gpu', '0', '--emb_size', '32',
                    '--epoch', '100', '--early_stop', '0', '--batch_size', '4096',
                    '--eval_batch_size', '512', '--num_workers', '0',
                    '--topk', '5,10,20,50', '--metric', 'NDCG,HR',
                    '--main_metric', 'NDCG@20',
                ],
            })
    for seed in range(42, 45):
        for tag, ds in datasets:
            for model in ('BUIR', 'DirectAU'):
                tasks.append({
                    'name': f'faithful_{model.lower()}_{tag}_s{seed}',
                    'args': [
                        '--model_name', model, '--dataset', ds,
                        '--random_seed', str(seed), '--lr', '0.001', '--l2', '1e-6',
                        '--gpu', '0', '--emb_size', '32', '--epoch', '100',
                        '--early_stop', '0', '--batch_size', '1024', '--eval_batch_size', '512',
                        '--num_workers', '0', '--topk', '5,10,20,50',
                        '--metric', 'NDCG,HR', '--main_metric', 'NDCG@20',
                    ],
                })
    return tasks


class PlanBuilder:
    def __init__(self, existing):
        self.tasks, self.signatures, self.by_name = [], {}, {}
        self.selection_groups = {}
        for original in existing['tasks'][:24]:
            task = copy.deepcopy(original)
            parsed = flags(task['args'])
            model = parsed['--model_name']
            study = ('supplemental_teacher' if model == 'SimRecTeacher' else
                     'main' if model == 'SimRec' else 'added_baseline')
            task.update(study=study, memberships=[{'study': study,
                        'dataset': parsed['--dataset'], 'seed': int(parsed['--random_seed'])}])
            self.tasks.append(task)
            self.by_name[task['name']] = task

    def add(self, name, study, dataset, model, seed=42, params=None,
            teacher=None, dependencies=None, membership=None):
        config = {
            'model_name': model, 'dataset': dataset,
            'path': str(WORKSPACE / '复现工作区/SimRec/Datasets'),
            'random_seed': seed, 'gpu': '0', 'emb_size': 32, 'epoch': 100,
            'early_stop': 0, 'batch_size': 4096, 'eval_batch_size': 128,
            'num_workers': 0, 'topk': '20,40', 'metric': 'Recall,NDCG',
            'main_metric': 'NDCG@20', 'validation_every': 3,
            'eval_item_chunk': 65536, 'lr': .001, 'l2': 0, 'num_neg': 1,
        }
        if model in ('MatrixSimRec', 'MatrixSimRecTeacher'):
            config.update(n_layers=PRESETS[dataset]['teacher_layers'], reg=PRESETS[dataset]['reg'])
        if model == 'MatrixSimRec':
            config.update({key: value for key, value in PRESETS[dataset].items()
                           if key != 'teacher_layers'})
            config.update(mlp_layers=1, distill_batch=100000, candidate_chunk=8192,
                          adaptive_eps=.2, l2_user=1., l2_item=1.,
                          l3_ui=1., l3_uu=1., l3_ii=1.)
        if model == 'MatrixMLPBPR':
            config.update(mlp_layers=1, reg=PRESETS[dataset]['reg'])
        if model == 'PaperBaseline':
            config.update(baseline_layers=2, baseline_ssl=.1, baseline_temp=.2,
                          baseline_proto=1e-6, baseline_clusters=1000,
                          baseline_cluster_every=3, baseline_dropout=.1,
                          candidate_chunk=8192)
        if model == 'MatrixBUIR':
            config.update(momentum=.995, l2=1e-6)
        if model == 'MatrixDirectAU':
            config.update(gamma=1., l2=1e-6)
        config.update(params or {})
        if model == 'PaperBaseline' and config.get('paper_model') == 'neumf':
            # Pairwise MLP scoring materializes larger hidden activations.
            config['eval_item_chunk'] = 8192
        if teacher:
            config['teacher_path'] = str(ROOT / 'runs' / teacher / 'best.pt')
        member = {'study': study, 'dataset': dataset, 'seed': seed, **(membership or {})}
        signature = json.dumps(config, sort_keys=True, ensure_ascii=False)
        if signature in self.signatures:
            existing = self.by_name[self.signatures[signature]]
            existing['memberships'].append(member)
            return existing['name']
        task = {
            'name': name, 'study': study, 'entry_point': 'src/matrix_main.py',
            'args': [value for key, value in config.items() for value in ('--' + key, str(value))],
            'depends_on': list(dict.fromkeys(([teacher] if teacher else []) + (dependencies or []))),
            'memberships': [member],
            'configuration_sha256': hashlib.sha256(signature.encode('utf-8')).hexdigest(),
        }
        self.tasks.append(task)
        self.by_name[name] = task
        self.signatures[signature] = name
        return name

    def teacher(self, data, seed=42, params=None, study='own_teacher', tag=None):
        return self.add(tag or f'core_teacher_{data}_s{seed}', study, data,
                        'MatrixSimRecTeacher', seed, params)

    def student(self, data, teacher, seed=42, params=None, study='main', tag=None, membership=None):
        return self.add(tag or f'core_student_{data}_s{seed}', study, data,
                        'MatrixSimRec', seed, params, teacher, membership=membership)


def build(existing):
    plan = PlanBuilder(existing)
    teachers = {}
    # Place each fixed teacher before its main student, giving early throughput data.
    for data in ORIGINAL_DATA:
        teachers[data] = plan.teacher(data)
        plan.student(data, teachers[data])
    for seed in range(43, 47):
        for data in ORIGINAL_DATA:
            plan.student(data, teachers[data], seed)

    defaults, tuning_groups = {}, {}
    core = ('lightgcn', 'sgl', 'ncl', 'hccf')
    for name, source_params in BASELINES.items():
        for data in ORIGINAL_DATA:
            params = {key.replace('-', '_'): value for key, value in source_params.items() if key != 'baseline'}
            params['paper_model'] = name
            if name == 'gccf' and data == 'amazon':
                params['baseline_layers'] = 4
            tag = f'core_baseline_{name}_{data}_s42'
            defaults[name, data] = plan.add(tag, 'paper_baseline', data, 'PaperBaseline', params=params)
            if name in core:
                group_id = f'paper_{name}_{data}'
                candidates = [tag]
                for scale in (.1, 10.):
                    variant = dict(params, reg=float(params['reg']) * scale)
                    suffix = 'reglow' if scale < 1 else 'reghigh'
                    candidates.append(plan.add(f'core_tune_{name}_{data}_{suffix}_s42',
                                      'baseline_tuning', data, 'PaperBaseline', params=variant,
                                      membership={'selection_group': group_id}))
                tuning_groups[name, data] = group_id
                plan.selection_groups[group_id] = {
                    'candidate_tasks': candidates, 'metric': 'NDCG@20', 'phase': 'validation',
                    'selected_seed42_result': 'winner', 'target_tasks': [],
                    'override_args': ['--reg', '--baseline_layers', '--baseline_ssl', '--baseline_temp',
                                      '--baseline_proto', '--baseline_clusters',
                                      '--baseline_cluster_every', '--baseline_dropout'],
                    'tie_break': 'candidate_tasks order',
                }
    for seed in SEEDS[1:]:
        for name, source_params in BASELINES.items():
            for data in ORIGINAL_DATA:
                params = {key.replace('-', '_'): value for key, value in source_params.items() if key != 'baseline'}
                params['paper_model'] = name
                if name == 'gccf' and data == 'amazon':
                    params['baseline_layers'] = 4
                group = tuning_groups.get((name, data))
                dependencies = plan.selection_groups[group]['candidate_tasks'] if group else []
                tag = plan.add(f'core_baseline_{name}_{data}_s{seed}', 'paper_baseline', data,
                               'PaperBaseline', seed, params, dependencies=dependencies)
                if group:
                    plan.by_name[tag]['resolve_configuration_from'] = group
                    plan.selection_groups[group]['target_tasks'].append(tag)

    for seed in SEEDS:
        for data in ORIGINAL_DATA:
            for method in ('BUIR', 'DirectAU'):
                plan.add(f'core_{method.lower()}_{data}_s{seed}', 'added_baseline', data,
                         'Matrix' + method, seed)
            teacher = teachers[data] if seed == 42 else plan.teacher(data, seed)
            plan.student(data, teacher, seed, study='own_pipeline', tag=f'core_ownstudent_{data}_s{seed}')
            plan.add(f'core_mlpbpr_{data}_s{seed}', 'mlp_bpr', data, 'MatrixMLPBPR', seed)

    for seed in SEEDS:
        for data in ORIGINAL_DATA:
            for variant in VARIANTS:
                params = {key: 0. for key in SWITCHES[variant]}
                plan.student(data, teachers[data], seed, params, 'ablation',
                             f'core_ablation_{data}_{variant}_s{seed}', {'variant': variant})

    for data in ('gowalla', 'yelp'):
        for size in (1000, 5000, 10000, 50000, 500000):
            plan.student(data, teachers[data], params={'distill_batch': size}, study='sample_size',
                         tag=f'core_sample_{data}_{size}_s42', membership={'distill_batch': size})
        # 12 added jobs per dataset: 6 dimension pairs, 2 MLP depths, 4 teacher-depth pairs.
        for dimension in (8, 16, 64):
            teacher = plan.teacher(data, params={'emb_size': dimension}, study='capacity',
                                   tag=f'core_dimension_teacher_{data}_d{dimension}_s42')
            plan.student(data, teacher, params={'emb_size': dimension}, study='capacity',
                         tag=f'core_dimension_student_{data}_d{dimension}_s42',
                         membership={'axis': 'dimension', 'dimension': dimension})
        for layers in (2, 3):
            plan.student(data, teachers[data], params={'mlp_layers': layers}, study='capacity',
                         tag=f'core_mlpdepth_{data}_l{layers}_s42', membership={'axis': 'mlp_layers'})
        for layers in ((2, 6) if data == 'gowalla' else (2, 4)):
            teacher = plan.teacher(data, params={'n_layers': layers}, study='capacity',
                                   tag=f'core_graphdepth_teacher_{data}_l{layers}_s42')
            plan.student(data, teacher, params={'n_layers': layers}, study='capacity',
                         tag=f'core_graphdepth_student_{data}_l{layers}_s42',
                         membership={'axis': 'teacher_layers', 'layers': layers})
        for phase in ('teacher', 'student'):
            for scale in (.1, 10.):
                value = PRESETS[data]['reg'] * scale
                suffix = 'low' if scale < 1 else 'high'
                if phase == 'teacher':
                    plan.teacher(data, params={'reg': value}, study='regularization',
                                 tag=f'core_reg_teacher_{data}_{suffix}_s42')
                else:
                    plan.student(data, teachers[data], params={'reg': value}, study='regularization',
                                 tag=f'core_reg_student_{data}_{suffix}_s42')

    for weight in ('softreg', 'cdreg', 'screg'):
        for scale in (.1, 10.):
            value = PRESETS['gowalla'][weight] * scale
            suffix = 'low' if scale < 1 else 'high'
            plan.student('gowalla', teachers['gowalla'], params={weight: value}, study='weight_axis',
                         tag=f'core_weight_gowalla_{weight}_{suffix}_s42')
    for weight, temperature in (('softreg', 'tempsoft'), ('cdreg', 'tempcd'), ('screg', 'tempsc')):
        for weight_scale in (.1, 1., 10.):
            for temperature_scale in (.1, 1., 10.):
                if weight_scale == temperature_scale == 1.:
                    continue
                params = {weight: PRESETS['yelp'][weight] * weight_scale,
                          temperature: PRESETS['yelp'][temperature] * temperature_scale}
                token = lambda value: str(value).replace('.', 'p')
                plan.student('yelp', teachers['yelp'], params=params, study='joint_grid',
                             tag=f'core_joint_yelp_{weight}_{token(weight_scale)}_{token(temperature_scale)}_s42',
                             membership={'weight': weight, 'temperature': temperature,
                                         'weight_multiplier': weight_scale,
                                         'temperature_multiplier': temperature_scale})

    memberships = Counter(member['study'] for task in plan.tasks for member in task['memberships'])
    if dict(memberships) != LOGICAL_COUNTS:
        raise AssertionError({'expected': LOGICAL_COUNTS, 'actual': dict(memberships)})
    seen = set()
    for task in plan.tasks:
        if task['name'] in seen:
            raise AssertionError('Duplicate task name: ' + task['name'])
        for dependency in task.get('depends_on', []):
            if dependency not in seen:
                raise AssertionError('Non-topological dependency: ' + dependency)
        seen.add(task['name'])
    return {
        'version': 3, 'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'scope': '45天核心方案.md; all final results use ReChorus Reader/Model/Runner; original three datasets use full-item multi-positive evaluation.',
        'budget': {'days': 45, 'assumed_gpu_hours_per_day': 12,
                   'planned_gpu_hours': [400, 450], 'status': 'estimate_pending_original_dataset_throughput'},
        'logical_counts': LOGICAL_COUNTS, 'logical_total': sum(LOGICAL_COUNTS.values()),
        'unique_training_tasks': len(plan.tasks),
        'teacher_policy': 'Main and ablations use each dataset\'s fixed native ReChorus teacher seed42. own_pipeline uses teacher seed matching student. Teacher graph has self-loops and layer-sum aggregation; it is separate from the LightGCN baseline.',
        'selection_groups': plan.selection_groups,
        'selection_policy': 'Use only validation NDCG@20. For the four tuned baselines, report the selected seed42 candidate plus seed43/44 trained with the selected hyperparameters; test never selects configurations.',
        'runtime_support': {'training': 'native matrix_main.py and all14 model adapters implemented; actual run state is recorded separately',
                            'dynamic_baseline_selection': 'implemented in ReChorus_连续执行.py; validation metrics only',
                            'analysis': 'analyze_native.py implemented; execute only on formal checkpoints; CUDA timing requires paused queue',
                            'delivery': 'pending'},
        'worker_environment': {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'},
        'evaluation_resources': 'All real items retained. New factorized models use 65536-item evaluation blocks; NeuMF keeps8192 for MLP activation memory. Training candidate_chunk remains8192.',
        'tasks': plan.tasks,
        'remaining_analysis_and_delivery': [
            {'name': 'representation', 'scope': 'analyze_native.py embeddings; MAD, t-SNE, KDE from formal native teacher/student/baseline checkpoints', 'status': 'adapter_ready_remaining_checkpoints_pending'},
            {'name': 'inference_timing', 'scope': 'analyze_native.py timing; matched device, batch size, warmup and repeated native model scoring; report timing protocol', 'status': 'adapter_ready_remaining_checkpoints_pending'},
            {'name': 'report', 'scope': 'Update 3000–5000 Chinese-character stage draft from verified results, figures preferably <=10, actual roles and conclusions', 'status': 'stage_draft_remaining_results_pending'},
            {'name': 'repository', 'scope': 'README, dependencies, commands, provenance and publish to GitHub/Gitee with link in report', 'status': 'pending_publication'},
            {'name': 'package', 'scope': 'Group number, two member names, actual division of work, required filename and final archive inspection', 'status': 'pending_member_information'},
        ],
        'explicit_scope_limits': [
            'Tmall remains outside previously confirmed scope; exact data and sampling rules unavailable.',
            'Original baseline repetitions are three seeds in the accepted core plan; the detailed guide suggests five.',
            'Optional original official_protocol/test-trajectory runs are not added; use validation selection with isolated test.',
            'SLRec and PinSage preserve recorded ID-only/framework adaptation limits; do not describe as exact paper-author implementations.',
            'Dense Cartesian searches are replaced by the explicit representative points listed here.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing', type=Path, default=ROOT / '实验计划.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/core_plan_candidate.json')
    parser.add_argument('--relocate-existing-paths', action='store_true',
                        help='For a new machine only: rebase preserved teacher paths, keeping historical results untouched.')
    args = parser.parse_args()
    if args.existing.is_file():
        existing = json.loads(args.existing.read_text(encoding='utf-8-sig'))
    else:
        existing = {'tasks': default_initial_tasks()}
    result = build(existing)
    if args.relocate_existing_paths:
        for task in result['tasks'][:24]:
            values = task['args']
            if '--teacher_path' in values:
                index = values.index('--teacher_path') + 1
                teacher_name = values[index].replace('\\', '/').split('/')[-2]
                values[index] = str(ROOT / 'runs' / teacher_name / 'best.pt')
        result['relocation'] = 'Preserved teacher paths rebased for a fresh run; historical result files are unchanged.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'logical_total': result['logical_total'],
                      'unique_training_tasks': result['unique_training_tasks'],
                      'selection_groups': len(result['selection_groups']),
                      'counts': result['logical_counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
