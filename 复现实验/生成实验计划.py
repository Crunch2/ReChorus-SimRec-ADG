from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '复现工作区/SimRec'
sys.path.insert(0, str(ROOT / '复现指导书/工具'))
import run_experiment as run

p = argparse.ArgumentParser()
p.add_argument('--candidate-chunk', type=int, default=8192)
p.add_argument('--epochs', type=int, default=100)
p.add_argument('--output', default=str(ROOT / '复现实验/实验计划.json'))
opts = p.parse_args()
tasks, unique, by_id = [], {}, {}
SEEDS = [42, 43, 44, 45, 46]
DATA = ['gowalla', 'yelp', 'amazon']
VALUES = ['10', '3', '1', '0.3', '0.1', '0.03', '0.01']


def train(tag, study, dataset, phase='student', seed=42, params=None, teacher_task=None, variant='full', protocol='validation', numerics='faithful'):
    args = ['--action', 'train', '--phase', phase, '--data', dataset, '--seed', str(seed), '--variant', variant,
            '--protocol', protocol, '--numerics', numerics, '--epoch', str(opts.epochs), '--run-name', 'r20261103_' + tag,
            '--teacher-cache', 'on', '--partition-backend', 'analytic', '--matmul-mode', 'tf32']
    if numerics != 'source':
        args += ['--candidate-chunk', str(opts.candidate_chunk)]
    for key, value in (params or {}).items():
        args += ['--' + key, str(value)]
    if teacher_task:
        args += ['--teacher', str(WORK / 'Runs' / teacher_task / 'best.mod')]
    cfg = run.configuration(run.parser().parse_args(args))
    ignore = {'action', 'run_name', 'run_dir', 'checkpoint', 'resume', 'fork_from', 'gpu', 'device'}
    key_cfg = {key: value for key, value in cfg.items() if key not in ignore and (key != 'teacher' or phase == 'student')}
    signature = json.dumps(key_cfg, sort_keys=True)
    membership = {'study': study, 'data': dataset, 'seed': seed, 'phase': phase, 'variant': variant, 'params': params or {}}
    if signature in unique:
        by_id[unique[signature]]['memberships'].append(membership)
        return unique[signature]
    key = cfg['run_name']
    task = {'id': key, 'kind': 'train', 'stage': study, 'data': dataset, 'phase': phase, 'seed': seed,
            'args': args, 'run_dir': cfg['run_dir'], 'checkpoint': 'best.mod' if protocol == 'validation' else 'last.mod',
            'depends_on': [teacher_task] if teacher_task else [], 'memberships': [membership],
            'configuration_sha256': hashlib.sha256(signature.encode()).hexdigest()}
    tasks.append(task)
    unique[signature], by_id[key] = key, task
    return key


def analysis(key, kind, data, extra, dependency=None):
    task = dict(id='r20261103_' + key, kind=kind, stage='representation_and_efficiency', data=data,
                depends_on=(dependency if isinstance(dependency,list) else [dependency]) if dependency else [], **extra)
    tasks.append(task)
    by_id[task['id']] = task


main = {}
for dataset in DATA:
    main[dataset, 42] = train(f'main_{dataset}_s42', 'main', dataset)
for dataset in DATA:
    student = main[dataset, 42]
    teacher = WORK / 'Models' / f'teacher_lightgcn_{dataset}.mod'
    selected = WORK / 'Runs' / student / 'best.mod'
    analysis(f'published_teacher_{dataset}', 'evaluate_published_teacher', dataset, {'checkpoint_path': str(teacher)})
    for role, path in [('teacher', teacher), ('student', selected)]:
        analysis(f'embeddings_{dataset}_{role}', 'embeddings', dataset,
                 {'checkpoint_path': str(path), 'output': str(ROOT / '复现实验/报告图表/embeddings' / f'{dataset}_{role}')}, student if role == 'student' else None)
    analysis(f'benchmark_{dataset}', 'benchmark', dataset,
             {'teacher_path': str(teacher), 'student_path': str(selected), 'output': str(ROOT / '复现实验/报告图表' / f'{dataset}_timing.json')}, student)
for seed in SEEDS[1:]:
    for dataset in DATA:
        main[dataset, seed] = train(f'main_{dataset}_s{seed}', 'main', dataset, seed=seed)

BASELINES={
    'sgl':{'baseline':'sgl','reg':'1e-4','baseline-ssl':'.1','baseline-temp':'.2','baseline-dropout':'.1'},
    'ncl':{'baseline':'ncl','reg':'1e-5','baseline-ssl':'1e-6','baseline-proto':'1e-7','baseline-temp':'.1','baseline-dropout':'0'},
    'hccf':{'baseline':'hccf','reg':'1e-7','baseline-ssl':'1e-3','baseline-temp':'1','baseline-dropout':'.5'},
    'lightgcn':{'baseline':'lightgcn','reg':'1e-4','baseline-dropout':'.1'},
    'biasmf':{'baseline':'biasmf','reg':'1e-5','baseline-dropout':'0'},
    'neumf':{'baseline':'neumf','reg':'1e-6','baseline-dropout':'0'},
    'ngcf':{'baseline':'ngcf','reg':'1e-5','baseline-dropout':'.1','baseline-layers':3},
    'gccf':{'baseline':'gccf','reg':'1e-5','baseline-dropout':'0','baseline-layers':3},
    'autorec':{'baseline':'autorec','reg':'1e-5','baseline-dropout':'0'},
    'gcmc':{'baseline':'gcmc','reg':'0','baseline-dropout':'.1'},
    'dgcf':{'baseline':'dgcf','reg':'1e-3','baseline-ssl':'.01','baseline-dropout':'0','baseline-layers':1},
    'stgcn':{'baseline':'stgcn','reg':'0','baseline-ssl':'.1','baseline-dropout':'.5','baseline-layers':2},
    'slrec':{'baseline':'slrec','reg':'1e-4','baseline-ssl':'.1','baseline-temp':'.07','baseline-dropout':'.1'},
    'pinsage':{'baseline':'pinsage','reg':'1e-4','baseline-dropout':'.5','baseline-layers':2},
}
for name,parameters in BASELINES.items():
    for seed in SEEDS:
        for dataset in DATA:
            effective=parameters.copy()
            if name=='gccf' and dataset=='amazon':
                effective['baseline-layers']=4
            baseline_task=train(f'baseline_{name}_{dataset}_s{seed}','baseline',dataset,phase='baseline',seed=seed,params=effective)
            if seed==42 and name in ['gccf','lightgcn','sgl','ncl','hccf','dgcf']:
                selected=WORK/'Runs'/baseline_task/'best.mod'
                analysis(f'embeddings_{dataset}_{name}','embeddings',dataset,
                         {'checkpoint_path':str(selected),'output':str(ROOT/'复现实验/报告图表/embeddings'/f'{dataset}_{name}')},baseline_task)
                analysis(f'benchmark_{dataset}_{name}','benchmark',dataset,
                         {'teacher_path':str(selected),'student_path':str(WORK/'Runs'/main[dataset,42]/'best.mod'),
                          'output':str(ROOT/'复现实验/报告图表'/f'{dataset}_{name}_timing.json')},[baseline_task,main[dataset,42]])

for dataset in DATA:
    for seed in SEEDS:
        teacher = train(f'ownteacher_{dataset}_s{seed}', 'own_teacher', dataset, phase='teacher', seed=seed)
        train(f'ownstudent_{dataset}_s{seed}', 'own_pipeline', dataset, seed=seed, teacher_task=teacher)
        train(f'mlpbpr_{dataset}_s{seed}', 'mlp_bpr', dataset, phase='mlp', seed=seed)
for variant in run.VARIANTS[1:]:
    for seed in SEEDS:
        for dataset in DATA:
            train(f'ablation_{dataset}_{variant}_s{seed}', 'ablation', dataset, seed=seed, variant=variant)
for dataset in ['gowalla', 'yelp']:
    for size in [1000, 5000, 10000, 50000, 100000, 500000]:
        for seed in SEEDS:
            train(f't1_{dataset}_{size}_s{seed}', 'sample_size', dataset, seed=seed, params={'topRange': size})
for weight in ['softreg', 'cdreg', 'screg']:
    for value in VALUES:
        train(f'weight_gowalla_{weight}_{value.replace(".","p")}', 'weight_grid', 'gowalla', params={weight: value})
for weight, temperature in [('softreg', 'tempsoft'), ('cdreg', 'tempcd'), ('screg', 'tempsc')]:
    for value in VALUES:
        for temp in VALUES:
            train(f'joint_yelp_{weight}_{value.replace(".","p")}_{temp.replace(".","p")}', 'joint_grid', 'yelp',
                  params={weight: value, temperature: temp})
for dataset in DATA:
    for phase in ['teacher', 'student']:
        for value in ['1e-3', '1e-4', '1e-5', '1e-6', '1e-7', '1e-8', '0']:
            train(f'reg_{dataset}_{phase}_{value}', 'regularization_grid', dataset, phase=phase, params={'reg': value})
for dataset in DATA:
    for dimension in [8, 16, 32, 64]:
        teacher = train(f'dimteacher_{dataset}_{dimension}', 'dimension_teacher', dataset, phase='teacher', params={'latdim': dimension})
        train(f'dimstudent_{dataset}_{dimension}', 'dimension_student', dataset, params={'latdim': dimension}, teacher_task=teacher)
    for layers in [1, 2, 3]:
        for seed in SEEDS:
            train(f'depth_{dataset}_{layers}_s{seed}', 'mlp_depth', dataset, seed=seed, params={'mlp-layers': layers})
    for layers in [2, 4, 6]:
        teacher = train(f'layerteacher_{dataset}_{layers}', 'graph_layers_teacher', dataset, phase='teacher', params={'gnn-layer': layers})
        train(f'layerstudent_{dataset}_{layers}', 'graph_layers_student', dataset, teacher_task=teacher)
for dataset in DATA:
    train(f'official_{dataset}_s42', 'official_protocol', dataset, protocol='official')

def priority(task):
    stage,seed=task['stage'],task.get('seed',42)
    if stage=='main': return 0 if seed==42 else 2
    if stage=='representation_and_efficiency': return 1
    if stage=='baseline': return 3 if seed==42 else 9
    if stage in ['own_teacher','own_pipeline','mlp_bpr']: return 4 if seed==42 else 10
    if stage=='ablation': return 5 if seed==42 else 15
    if stage=='sample_size': return 6 if seed==42 else 16
    if stage=='mlp_depth': return 7 if seed==42 else 17
    if stage.startswith('dimension') or stage.startswith('graph_layers'): return 7
    if stage=='official_protocol': return 8
    return {'weight_grid':11,'joint_grid':12,'regularization_grid':13}.get(stage,14)
tasks.sort(key=priority)

plan = {'created_date': '2026-11-03', 'priority': 'complete_experiments_multi_day', 'epochs': opts.epochs,
        'seeds': SEEDS, 'candidate_chunk': opts.candidate_chunk,
        'protocol': 'validation NDCG@20 selection then isolated all-item test @20/@40; train-only mask',
        'numerics': 'faithful: all-candidate log-space partition sums and original epsilon-smoothed soft-label CE',
        'tasks': tasks, 'unavailable_exact_experiments': [
            {'name': 'Tmall Table 4', 'status': 'outside_user_confirmed_scope', 'reason': 'User confirmed on 2026-11-03: reproduce the three public datasets first; no Tmall supplementary materials available.'},
            {'name': 'Other Table 2 baselines', 'status': 'adapted_with_recorded_scope', 'reason': 'All fourteen Table 2 method labels have explicit queued local implementations. SLRec is a SELFRec-framework ID-only adaptation; PinSage is a user/item ID walk adaptation with DGL library layer reference, not paper-author code or unpublished SimRec adapters. Original metadata CFM/uniform SSL sampling, PinSage Pinterest features/hard-negative curriculum and exact unpublished settings are separately recorded. Formal GPU results and independent validation tuning are still required.'}],
        'baseline_validation': {'sgl':'CPU equations and GPU debug passed','ncl':'CPU equations and GPU debug passed',
                                'hccf':'CPU equations and GPU debug passed',
                                'lightgcn':'CPU equations, gradients, optimizer/checkpoint and unified evaluation passed; GPU execution pending',
                                'biasmf':'CPU equations, gradients, optimizer/checkpoint and unified evaluation passed; GPU execution pending',
                                'neumf':'CPU author-network equivalence, gradients, optimizer/checkpoint and unified evaluation passed; GPU execution pending',
                                'ngcf':'CPU original-function loss/gradient with and without dropout, original graph, optimizer/checkpoint and evaluation passed; GPU pending',
                                'gccf':'CPU original three/four-layer function loss/gradient, graph, optimizer/checkpoint and evaluation passed; GPU pending',
                                'autorec':'CPU original forward, sparse/dense algebra, BPR/gradient, optimizer/checkpoint and evaluation passed; GPU pending',
                                'gcmc':'CPU original GCN/Dense/bilinear forward, one-hot/dropout, normalization, BPR/gradient and checkpoint/evaluation passed; GPU pending',
                                'dgcf':'CPU original v1 routing and distance-correlation functions, loss/gradient, cold-node extension, exact optimizer/RNG restart and all-item evaluation passed; GPU pending',
                                'stgcn':'CPU original Net/encoder/decoder/mask-sampler controls, BPR loss/gradients, removed-edge graph, global clipping, private RNG/Adam exact reload, shared training-loop resume and all-item evaluation passed; GPU pending',
                                'slrec':'CPU SELFRec source encoder and loss references, log-space equivalence/gradients, dropout/multiplicity, optimizer/RNG exact restore, shared train-loop resume and full-item evaluation passed; GPU pending',
                                'pinsage':'CPU DGL weighted-layer reference, serial walk visit/count/tie rules, margin/gradient, fixed evaluation, private sampler/Adam exact next epoch restore, shared train-loop resume and full-item evaluation passed; GPU pending'},
        'deduplication': 'Identical configuration and seed reused across studies; memberships preserve each planned comparison.'}
existing_path=ROOT/'复现实验/实验计划.json'
if existing_path.exists():
    existing=json.loads(existing_path.read_text(encoding='utf-8'))
    extensions=[task for task in existing['tasks'] if task['stage'] in ['baseline_tuning','baseline_tuned']]
    if extensions:
        position=next((index for index,task in enumerate(tasks) if task['stage']=='baseline' and task.get('seed',42)>42),len(tasks))
        tasks[position:position]=extensions
    for retry in existing['tasks']:
        if retry.get('recovery_of'):
            position=next(index for index,task in enumerate(tasks) if task['id']==retry['recovery_of'])+1
            tasks.insert(position,retry)
    for key in ['baseline_tuning','baseline_tuning_followup','scope_reduction']:
        if key in existing:
            plan[key]=existing[key]

target = Path(opts.output)
target.parent.mkdir(parents=True, exist_ok=True)
temporary=target.with_suffix('.tmp')
temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
temporary.replace(target)
counts = {}
for task in tasks:
    counts[task['stage']] = counts.get(task['stage'], 0) + 1
print(json.dumps({'tasks': len(tasks), 'training_tasks':sum(t['kind']=='train' for t in tasks), 'by_stage':counts, 'path':str(target)},ensure_ascii=False,indent=2))
