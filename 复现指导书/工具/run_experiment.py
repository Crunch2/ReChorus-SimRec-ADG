"""Explicit plan/train/evaluate/inspect actions for the prepared SimRec working copy."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import os
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / '复现工作区/SimRec'
SOURCE = WORK / 'methods/SimRec'
PRESETS = {
    'gowalla': dict(softreg=.1, cdreg=.01, screg=1., reg=1e-7, tempsoft=.03, tempcd=.1, tempsc=1., teacher_layers=4),
    'yelp': dict(softreg=10., cdreg=.1, screg=5., reg=1e-6, tempsoft=.01, tempcd=.1, tempsc=1., teacher_layers=6),
    'amazon': dict(softreg=1., cdreg=.1, screg=1., reg=1e-7, tempsoft=.03, tempcd=.1, tempsc=1., teacher_layers=8),
}
VARIANTS = ['full', 'no_l1', 'no_l2_user', 'no_l2_item', 'no_l2', 'no_l3_ui', 'no_l3_uu', 'no_l3_ii', 'no_l3', 'no_adaptive']


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action', choices=['plan', 'inspect', 'train', 'evaluate'], default='plan')
    p.add_argument('--phase', choices=['teacher', 'student', 'mlp', 'baseline'], default='student')
    p.add_argument('--baseline', choices=['sgl', 'ncl', 'hccf', 'lightgcn', 'biasmf', 'neumf', 'ngcf', 'gccf', 'autorec', 'gcmc', 'dgcf', 'stgcn', 'slrec', 'pinsage'])
    p.add_argument('--baseline-layers', type=int, default=2)
    p.add_argument('--baseline-ssl', type=float, default=.1)
    p.add_argument('--baseline-temp', type=float, default=.2)
    p.add_argument('--baseline-proto', type=float, default=1e-6)
    p.add_argument('--baseline-clusters', type=int, default=1000)
    p.add_argument('--baseline-cluster-every', type=int, default=3)
    p.add_argument('--baseline-dropout', type=float, default=.1)
    p.add_argument('--data', choices=list(PRESETS), default='gowalla')
    p.add_argument('--variant', choices=VARIANTS, default='full')
    p.add_argument('--protocol', choices=['validation', 'official'], default='validation')
    p.add_argument('--numerics', choices=['source', 'stable', 'faithful'], default='source')
    p.add_argument('--teacher-cache', choices=['on', 'off'], default='on')
    p.add_argument('--partition-backend', choices=['analytic', 'autograd'], default='analytic')
    p.add_argument('--matmul-mode', choices=['tf32', 'ieee'], default='tf32')
    p.add_argument('--candidate-chunk', type=int, default=None)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--gpu', default='0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epoch', type=int, default=100)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--tstBat', type=int, default=256)
    p.add_argument('--topRange', type=int, default=100000)
    p.add_argument('--latdim', type=int, default=32)
    p.add_argument('--gnn-layer', type=int, default=None)
    p.add_argument('--mlp-layers', type=int, choices=[1, 2, 3], default=1)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--eval-every', type=int, default=3)
    p.add_argument('--eval-ks', nargs='+', type=int, default=[20, 40])
    p.add_argument('--selection-k', type=int, default=20)
    p.add_argument('--test-mask', choices=['train', 'train_val'], default='train')
    p.add_argument('--run-name', default=None)
    p.add_argument('--teacher', default=None)
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--resume', default=None)
    p.add_argument('--fork-from', default=None,
                   help='Continue a completed last.mod in an independent run directory, preserving the source.')
    p.add_argument('--max-batches', type=int, default=None)
    for name in ['softreg', 'cdreg', 'screg', 'reg', 'tempsoft', 'tempcd', 'tempsc']:
        p.add_argument('--' + name, type=float, default=None)
    return p


def configuration(options):
    cfg = vars(options).copy()
    if options.phase == 'baseline' and not options.baseline:
        raise ValueError('Baseline phase requires --baseline.')
    defaults = PRESETS[options.data]
    for key in ['softreg', 'cdreg', 'screg', 'reg', 'tempsoft', 'tempcd', 'tempsc']:
        if cfg[key] is None:
            cfg[key] = defaults[key]
    cfg['gnn_layer'] = options.gnn_layer or defaults['teacher_layers']
    if options.phase == 'baseline':
        cfg['gnn_layer'] = options.baseline_layers
    cfg['l2_user'] = cfg['l2_item'] = cfg['l3_ui'] = cfg['l3_uu'] = cfg['l3_ii'] = 1.
    cfg['adaptive_eps'] = .2
    switches = {
        'no_l1': ('softreg',), 'no_l2_user': ('l2_user',), 'no_l2_item': ('l2_item',), 'no_l2': ('cdreg',),
        'no_l3_ui': ('l3_ui',), 'no_l3_uu': ('l3_uu',), 'no_l3_ii': ('l3_ii',), 'no_l3': ('screg',), 'no_adaptive': ('adaptive_eps',),
    }
    for key in switches.get(options.variant, ()):
        cfg[key] = 0.
    if options.phase == 'mlp':
        cfg['softreg'] = cfg['cdreg'] = cfg['screg'] = 0.
    cfg['candidate_chunk'] = options.candidate_chunk if options.candidate_chunk is not None else (0 if options.numerics == 'source' else 4096)
    if options.numerics == 'source' and cfg['candidate_chunk'] != 0:
        raise ValueError('Full-candidate chunking requires --numerics stable or faithful.')
    if min(options.batch, options.tstBat, options.topRange, options.latdim, options.epoch, options.eval_every) <= 0:
        raise ValueError('Batch sizes, dimensions, epochs and evaluation interval must be positive.')
    if cfg['candidate_chunk'] < 0 or cfg['gnn_layer'] < (1 if options.phase == 'baseline' else 2):
        raise ValueError('Chunk must be nonnegative; baseline layers must be positive and teacher layers at least two.')
    if options.phase == 'baseline' and options.baseline == 'dgcf' and (options.latdim % 4 or options.baseline_layers > 3):
        raise ValueError('DGCF_v1 needs a dimension divisible by four and one to three layers.')
    if any(cfg[name] <= 0 for name in ['tempsoft', 'tempcd', 'tempsc']):
        raise ValueError('Temperatures must be positive.')
    if any(cfg[name] < 0 for name in ['softreg', 'cdreg', 'screg', 'reg']):
        raise ValueError('Loss weights must be nonnegative.')
    if options.lr <= 0 or any(k <= 0 for k in options.eval_ks):
        raise ValueError('Learning rate and K values must be positive.')
    if options.selection_k not in options.eval_ks:
        raise ValueError('selection-k must be included in eval-ks.')
    if options.max_batches is not None and options.max_batches <= 0:
        raise ValueError('max-batches must be positive when specified.')
    cfg['teacher'] = str(Path(options.teacher).resolve()) if options.teacher else str(WORK / 'Models' / f'teacher_lightgcn_{options.data}.mod')
    for key in ['checkpoint', 'resume', 'fork_from']:
        if cfg[key]:
            cfg[key] = str(Path(cfg[key]).resolve())
    cfg['run_name'] = options.run_name or f'{options.data}_{options.phase}_{options.variant}_{options.protocol}_s{options.seed}_{options.numerics}'
    if not cfg['run_name'] or any(not (char.isascii() and (char.isalnum() or char in '-_')) for char in cfg['run_name']):
        raise ValueError('run-name must use ASCII letters, digits, hyphens and underscores.')
    cfg['run_dir'] = str(WORK / 'Runs' / cfg['run_name'])
    cfg['source_commit'] = '0b0f66ba8b64cf5e8d2ae3fd509df50438ede411'
    cfg['training_scope'] = 'subset_debug' if options.max_batches else 'full_training_split'
    return cfg


def load_runtime(cfg):
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg['gpu']
    sys.path.insert(0, str(ROOT / '复现实验'))
    sys.path.insert(0, str(SOURCE))
    original_argv = sys.argv[:]
    sys.argv = [original_argv[0]]
    import Params
    sys.argv = original_argv
    for key, value in cfg.items():
        setattr(Params.args, key, value)
    import numpy as np
    import torch as t
    from DataHandler import DataHandler, TstData
    from Model import Model, LightGCN, MLPNet
    from Utils.Utils import calcRegLoss
    if cfg['device'] == 'cuda' and not t.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python environment; install the CUDA wheel described in the guide.')
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    t.manual_seed(cfg['seed'])
    if t.cuda.is_available():
        t.cuda.manual_seed_all(cfg['seed'])
    t.backends.cudnn.benchmark = False
    t.backends.cudnn.deterministic = True
    t.backends.cuda.matmul.allow_tf32 = cfg['matmul_mode'] == 'tf32'
    tree = ast.parse((SOURCE / 'Main.py').read_text(encoding='utf-8'))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Coach')
    metric = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == 'calcRes')
    namespace = {'np': np, 'args': Params.args}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[metric], type_ignores=[])), str(SOURCE / 'Main.py'), 'exec'), namespace)
    runtime = dict(np=np, t=t, args=Params.args, DataHandler=DataHandler, TstData=TstData,
                   Model=Model, LightGCN=LightGCN, MLPNet=MLPNet, calcRegLoss=calcRegLoss, calcRes=namespace['calcRes'])
    if cfg['phase'] == 'baseline':
        from baseline_models import BaselineWrapper
        runtime['BaselineWrapper'] = BaselineWrapper
    return runtime


def load_checkpoint(rt, path, device='cpu'):
    return rt['t'].load(path, map_location=device, weights_only=False)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append_csv(path, row):
    exists = path.exists()
    with path.open('a', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def evaluate(rt, model, phase, handler, loader, cfg):
    t, args = rt['t'], rt['args']
    start = time.perf_counter()
    was_training = model.training
    model.eval()
    results = {k: [0., 0.] for k in cfg['eval_ks']}
    with t.no_grad():
        if phase == 'baseline':
            encoded = model.encode()
        elif phase == 'teacher':
            users, items = model(handler.torchBiAdj)
        else:
            net = model.student if phase == 'student' else model
            raw_users, raw_items = net()
            users = net.MLP.featureExtract(raw_users)
            items = net.MLP.featureExtract(raw_items)
        for ids, mask in loader:
            ids_device = ids.long().to(cfg['device'])
            scores = model.score_batch(ids_device, encoded) if phase == 'baseline' else users[ids_device] @ items.T
            mask = mask.to(device=cfg['device'], dtype=scores.dtype)
            scores = scores * (1 - mask) - mask * 1e8
            for k in cfg['eval_ks']:
                args.topk = k
                top = t.topk(scores, k, dim=1).indices.cpu().numpy()
                values = rt['calcRes'](None, top, loader.dataset.tstLocs, ids.numpy())
                results[k][0] += float(values[0])
                results[k][1] += float(values[1])
    model.train(was_training)
    if phase == 'student':
        model.teacher.eval()
    if t.cuda.is_available() and cfg['device'] == 'cuda':
        t.cuda.synchronize()
    count = len(loader.dataset)
    if count == 0:
        raise ValueError('Evaluation split contains no users.')
    return {k: {'Recall': values[0] / count, 'NDCG': values[1] / count} for k, values in results.items()}, time.perf_counter() - start


def make_loaders(rt, cfg):
    handler = rt['DataHandler']()
    handler.LoadData()
    if max(cfg['eval_ks']) > rt['args'].item:
        raise ValueError('K exceeds item count.')
    trn = handler.loadOneFile(handler.trnfile)
    val = handler.loadOneFile(str(Path(handler.predir) / 'valMat.pkl'))
    cfg['data_sha256'] = {name: fingerprint(Path(handler.predir) / name) for name in ['trnMat.pkl', 'valMat.pkl', 'tstMat.pkl']}
    val_dataset = rt['TstData'](val, trn)
    val_loader = rt['t'].utils.data.DataLoader(val_dataset, batch_size=cfg['tstBat'], shuffle=False, num_workers=0)
    test_loader = handler.tstLoader
    if cfg['test_mask'] == 'train_val':
        tst = handler.loadOneFile(handler.tstfile)
        dataset = rt['TstData'](tst, (trn + val).tocoo())
        test_loader = rt['t'].utils.data.DataLoader(dataset, batch_size=cfg['tstBat'], shuffle=False, num_workers=0)
    return handler, val_loader, test_loader


def save_checkpoint(rt, path, model, optimizer, epoch, best, cfg):
    t = rt['t']
    content = {'model': model, 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'best_validation_ndcg': best, 'config': cfg,
               'rng': {'python': random.getstate(), 'numpy': rt['np'].random.get_state(), 'torch': t.get_rng_state(),
                       'cuda': t.cuda.get_rng_state_all() if t.cuda.is_available() else []}}
    temporary = path.with_suffix('.tmp')
    t.save(content, temporary)
    temporary.replace(path)
    metadata = {'epoch': epoch, 'max_epoch': cfg['epoch'], 'phase': cfg['phase'], 'data': cfg['data'],
                'best_validation_ndcg': best if best != -float('inf') else None}
    meta_path = path.with_suffix('.meta.json')
    meta_temp = meta_path.with_suffix('.tmp')
    meta_temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    meta_temp.replace(meta_path)


def restore_rng(rt, rng):
    random.setstate(rng['python'])
    rt['np'].random.set_state(rng['numpy'])
    rt['t'].set_rng_state(rng['torch'].cpu())
    if rt['t'].cuda.is_available() and rng['cuda']:
        rt['t'].cuda.set_rng_state_all([state.cpu() for state in rng['cuda']])


def train(rt, cfg, handler, val_loader, test_loader):
    t = rt['t']
    run_dir = Path(cfg['run_dir'])
    if cfg.get('fork_from') and not cfg['resume']:
        from baseline_budget import fork_checkpoint
        cfg['resume'] = str(fork_checkpoint(cfg['fork_from'], run_dir))
    if cfg.get('fork_from'):
        cfg['fork_helper_sha256'] = fingerprint(ROOT / '复现实验/baseline_budget.py')
    start_epoch, best = 1, -float('inf')
    if cfg['resume']:
        resume_path = Path(cfg['resume']).resolve()
        checkpoint = load_checkpoint(rt, resume_path, cfg['device'])
        old = checkpoint['config']
        for key in ['data', 'phase', 'variant', 'protocol', 'numerics', 'candidate_chunk', 'seed', 'batch', 'topRange', 'latdim', 'mlp_layers',
                    'lr', 'softreg', 'cdreg', 'screg', 'reg', 'tempsoft', 'tempcd', 'tempsc', 'eval_every', 'eval_ks', 'selection_k', 'test_mask', 'max_batches', 'data_sha256',
                    'baseline', 'baseline_layers', 'baseline_ssl', 'baseline_temp', 'baseline_proto', 'baseline_clusters', 'baseline_cluster_every', 'baseline_dropout', 'partition_backend', 'matmul_mode']:
            if old.get(key) != cfg.get(key):
                raise ValueError(f'Resume configuration changed: {key}')
        model = checkpoint['model'].to(cfg['device'])
        run_dir = resume_path.parent
        cfg['run_dir'] = str(run_dir)
        cfg['gnn_layer'] = old['gnn_layer']
        if 'teacher_sha256' in old:
            cfg['teacher_sha256'] = old['teacher_sha256']
        # Baseline source/adapter metadata is added by its constructor. Resume
        # restores a model directly, so retain that metadata without replacing
        # any CLI parameter that was checked above.
        for key, value in old.items():
            if key.startswith('baseline_') and key not in cfg:
                cfg[key] = value
        history = list(old.get('resume_history', []))
        entry = {'checkpoint': str(resume_path), 'completed_epoch': checkpoint['epoch'],
                 'previous_runner_sha256': old.get('runner_sha256'),
                 'current_runner_sha256': fingerprint(__file__)}
        if cfg['phase'] == 'baseline':
            entry['current_baseline_source_sha256'] = {
                name: fingerprint(ROOT / '复现实验' / name) for name in [
                    'baseline_models.py', 'baseline_numerics.py', 'additional_baselines.py',
                    'graph_baselines.py', 'autoencoder_baselines.py', 'disentangled_baseline.py',
                    'stacked_baseline.py', 'walk_baseline.py', 'routing_numerics.py']}
        history.append(entry)
        cfg['resume_history'] = history
        start_epoch = checkpoint['epoch'] + 1
        best = checkpoint['best_validation_ndcg']
        if start_epoch > cfg['epoch']:
            raise ValueError('Resume target epoch must exceed the last completed epoch.')
        # An interrupted epoch can have written its CSV row before the checkpoint.
        for filename in ['losses.csv', 'metrics.csv']:
            file = run_dir / filename
            if file.exists():
                with file.open(encoding='utf-8-sig', newline='') as stream:
                    reader = csv.DictReader(stream)
                    fields = reader.fieldnames
                    saved = [row for row in reader if int(row['epoch']) <= checkpoint['epoch']]
                temporary = file.with_suffix('.tmp')
                with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(saved)
                temporary.replace(file)
    else:
        if run_dir.exists():
            raise FileExistsError(f'Run directory exists: {run_dir}. Choose a new run-name or use --resume.')
        if cfg['phase'] == 'baseline':
            model = rt['BaselineWrapper'](cfg, handler).to(cfg['device'])
        elif cfg['phase'] == 'teacher':
            model = rt['LightGCN']().to(cfg['device'])
        elif cfg['phase'] == 'mlp':
            model = rt['MLPNet']().to(cfg['device'])
        else:
            teacher = load_checkpoint(rt, cfg['teacher'], 'cpu')['model']
            if tuple(teacher.uEmbeds.shape) != (rt['args'].user, cfg['latdim']) or tuple(teacher.iEmbeds.shape) != (rt['args'].item, cfg['latdim']):
                raise ValueError('Teacher shape does not match data or latdim. Train a matching teacher for dimension experiments.')
            cfg['gnn_layer'] = len(teacher.gcnLayers)
            rt['args'].gnn_layer = cfg['gnn_layer']
            cfg['teacher_sha256'] = fingerprint(cfg['teacher'])
            teacher = teacher.to(cfg['device']).eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            model = rt['Model'](teacher).to(cfg['device'])
        run_dir.mkdir(parents=True)
    # Keep the original execution path when resuming checkpoints made before this optimization.
    if cfg['resume']:
        cfg['skip_zero_weight_losses'] = old.get('skip_zero_weight_losses', False)
    else:
        cfg['skip_zero_weight_losses'] = (cfg['phase'] == 'student' and cfg['numerics'] == 'faithful'
                                          and cfg['partition_backend'] == 'analytic')
    rt['args'].skip_zero_weight_losses = cfg['skip_zero_weight_losses']
    parameters = model.student.parameters() if cfg['phase'] == 'student' else model.parameters()
    optimizer = t.optim.Adam(parameters, lr=cfg['lr'], weight_decay=0)
    if cfg['resume']:
        optimizer.load_state_dict(checkpoint['optimizer'])
        restore_rng(rt, checkpoint['rng'])
    cfg['resolved_user_count'] = rt['args'].user
    cfg['resolved_item_count'] = rt['args'].item
    if cfg['phase'] == 'baseline':
        cfg['baseline_budget_eval_points'] = [100, 200, 400, 800]
    cfg['execution_source_sha256'] = {str(path.relative_to(SOURCE)): fingerprint(path) for path in SOURCE.rglob('*.py')}
    cfg['runner_sha256'] = fingerprint(__file__)
    cfg['runtime'] = {'python': sys.version, 'torch': t.__version__, 'cuda': t.version.cuda,
                      'numpy': rt['np'].__version__, 'gpu': t.cuda.get_device_name(0) if t.cuda.is_available() else None}
    (run_dir / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
    for epoch in range(start_epoch, cfg['epoch'] + 1):
        start = time.perf_counter()
        if cfg['device'] == 'cuda':
            t.cuda.reset_peak_memory_stats()
        model.train()
        if cfg['phase'] == 'student':
            model.teacher.eval()
        handler.trnLoader.dataset.negSampling()
        if cfg['phase'] == 'baseline':
            model.start_epoch(epoch)
        totals = {key: 0. for key in ['total', 'mainLoss', 'contrastDistill', 'softTargetDistill', 'selfContrast', 'regLoss', 'userStrongRegRatio', 'itemStrongRegRatio']}
        batches = 0
        for ancs, poss, negs in handler.trnLoader:
            ancs, poss, negs = [values.long().to(cfg['device']) for values in (ancs, poss, negs)]
            if cfg['phase'] == 'baseline':
                loss, terms = model.training_loss(ancs, poss, negs)
            elif cfg['phase'] == 'student':
                loss, terms = model.calcLoss(handler.torchBiAdj, ancs, poss, negs, optimizer)
            else:
                users, items = model(handler.torchBiAdj) if cfg['phase'] == 'teacher' else model()
                scores = model.pairPredictwEmbeds(users, items, ancs, poss, negs)
                main = t.nn.functional.softplus(-scores).mean() if cfg['numerics'] == 'stable' else -scores.sigmoid().log().mean()
                reg_params = [model.uEmbeds, model.iEmbeds]
                regularizer = rt['calcRegLoss'](params=reg_params) * cfg['reg']
                loss, terms = main + regularizer, {'mainLoss': main, 'regLoss': regularizer}
            if not t.isfinite(loss).item():
                raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {batches + 1}. Last saved checkpoint is retained.')
            optimizer.zero_grad()
            loss.backward()
            if cfg['phase'] == 'baseline':
                model.clip_gradients()
            optimizer.step()
            batches += 1
            totals['total'] += loss.item()
            for key, value in terms.items():
                totals[key] += float(value.detach().item())
            if cfg['max_batches'] and batches >= cfg['max_batches']:
                break
        if cfg['device'] == 'cuda':
            t.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak_mib = t.cuda.max_memory_allocated() / 1024**2 if cfg['device'] == 'cuda' else 0.
        append_csv(run_dir / 'losses.csv', dict(epoch=epoch, **{key: value / batches for key, value in totals.items()}, seconds=elapsed, peak_allocated_mib=peak_mib))
        print(f'Epoch {epoch}/{cfg["epoch"]}: loss={totals["total"]/batches:.6f}, train_seconds={elapsed:.2f}', flush=True)
        if ((epoch - 1) % cfg['eval_every'] == 0 or epoch == cfg['epoch']
                or (cfg['phase'] == 'baseline' and epoch in cfg['baseline_budget_eval_points'])):
            split = 'validation' if cfg['protocol'] == 'validation' else 'test'
            loader = val_loader if split == 'validation' else test_loader
            metrics, seconds = evaluate(rt, model, cfg['phase'], handler, loader, cfg)
            for k, result in metrics.items():
                append_csv(run_dir / 'metrics.csv', dict(epoch=epoch, split=split, K=k, **result, seconds=seconds))
            print(split, metrics, flush=True)
            if split == 'validation' and metrics[cfg['selection_k']]['NDCG'] > best:
                best = metrics[cfg['selection_k']]['NDCG']
                save_checkpoint(rt, run_dir / 'best.mod', model, optimizer, epoch, best, cfg)
        save_checkpoint(rt, run_dir / 'last.mod', model, optimizer, epoch, best, cfg)
    # A resumed extension can retain a best model selected before the extension.
    # Preserve that model/epoch and record the complete final training budget.
    best_path = run_dir / 'best.mod'
    if cfg['resume'] and cfg['protocol'] == 'validation' and best_path.exists():
        selected = load_checkpoint(rt, best_path, 'cpu')
        selected['config'] = cfg.copy()
        temporary = best_path.with_suffix('.tmp')
        t.save(selected, temporary)
        temporary.replace(best_path)
    print('Training finished. Checkpoint:', run_dir / ('best.mod' if cfg['protocol'] == 'validation' else 'last.mod'))


def main():
    options = parser().parse_args()
    cfg = configuration(options)
    if not (WORK / 'reproduction_changes.json').exists():
        raise FileNotFoundError('Run prepare_workcopy.py first.')
    if cfg['action'] == 'plan':
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return
    rt = load_runtime(cfg)
    if cfg['action'] == 'inspect':
        path = cfg['checkpoint'] or cfg['teacher']
        obj = load_checkpoint(rt, path, 'cpu')['model']
        net = obj.student if hasattr(obj, 'student') else obj
        result = {'path': str(path), 'class': type(obj).__name__, 'users_shape': list(net.uEmbeds.shape), 'items_shape': list(net.iEmbeds.shape)}
        if hasattr(net, 'gcnLayers'):
            result['graph_layers'] = len(net.gcnLayers)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    os.chdir(SOURCE)
    handler, val_loader, test_loader = make_loaders(rt, cfg)
    if cfg['action'] == 'train':
        train(rt, cfg, handler, val_loader, test_loader)
        return
    if not cfg['checkpoint']:
        raise ValueError('--checkpoint is required for evaluate.')
    checkpoint_path = Path(cfg['checkpoint']).resolve()
    checkpoint = load_checkpoint(rt, checkpoint_path, cfg['device'])
    model = checkpoint['model'].to(cfg['device'])
    if hasattr(model, 'student'):
        phase = 'student'
    elif getattr(model, 'is_baseline', False):
        phase = 'baseline'
    elif hasattr(model, 'gcnLayers'):
        phase = 'teacher'
    else:
        phase = 'mlp'
    if checkpoint.get('config', {}).get('data', cfg['data']) != cfg['data']:
        raise ValueError('Checkpoint dataset differs from --data.')
    if checkpoint.get('config', {}).get('data_sha256', cfg['data_sha256']) != cfg['data_sha256']:
        raise ValueError('Dataset files changed since the checkpoint was trained.')
    net = model.student if phase == 'student' else model
    if net.uEmbeds.shape[0] != rt['args'].user or net.iEmbeds.shape[0] != rt['args'].item:
        raise ValueError('Checkpoint shape differs from the selected data.')
    metrics, seconds = evaluate(rt, model, phase, handler, test_loader, cfg)
    result = {'dataset': cfg['data'], 'phase': phase, 'checkpoint': str(checkpoint_path), 'checkpoint_sha256': fingerprint(checkpoint_path),
              'epoch': checkpoint.get('epoch'), 'test_mask': cfg['test_mask'], 'test_users': len(test_loader.dataset),
              'metrics': metrics, 'seconds': seconds, 'training_config': checkpoint.get('config'),
              'evaluation_runtime': {'torch': rt['t'].__version__, 'device': cfg['device'], 'numpy': rt['np'].__version__, 'matmul_mode': cfg['matmul_mode']}}
    output = checkpoint_path.parent / f'{checkpoint_path.stem}_test_{cfg["test_mask"]}.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('Result file:', output)


if __name__ == '__main__':
    main()
