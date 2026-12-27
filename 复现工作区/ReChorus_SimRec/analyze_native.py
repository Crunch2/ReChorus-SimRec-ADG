"""Analyze formal ReChorus checkpoints without changing training or its state.

Examples (from this directory):
  python analyze_native.py embeddings --tasks core_teacher_gowalla_s42 core_student_gowalla_s42
  python analyze_native.py timing --tasks core_teacher_gowalla_s42 core_student_gowalla_s42 --device cuda

Embeddings always run on CPU. CUDA timing requires the training queue to be
paused/finished and acquires its worker lock; this program never pauses it.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


@contextmanager
def exclusive_cuda():
    from queue_runtime import (acquire_lock, effective_control, has_runnable_tasks,
                               queue_running, release_lock, worker_running)
    if queue_running() or worker_running():
        raise RuntimeError('CUDA timing requires the ReChorus queue and worker to be stopped first.')
    if effective_control().get('action') != 'pause' and has_runnable_tasks():
        raise RuntimeError('Pause the pending training queue before CUDA timing.')
    lock = acquire_lock('worker.lock')
    if lock is None:
        raise RuntimeError('A ReChorus worker already holds the GPU lock.')
    try:
        yield
    finally:
        release_lock(lock)


def load_native(task, device):
    import torch
    from utils import utils
    path = (ROOT / 'runs' / task / 'best.results.json').resolve()
    if not path.is_relative_to(ROOT / 'runs'):
        raise ValueError('Task must refer to a run under this project.')
    result = json.loads(path.read_text(encoding='utf-8'))
    if result.get('debug') or result.get('framework') != 'ReChorus1.0':
        raise ValueError('Analysis requires a completed, non-debug native matrix run.')
    configuration = dict(result['configuration'])
    checkpoint = path.parent / 'best.pt'
    if sha256(checkpoint) != result['checkpoint_sha256']:
        raise ValueError('Checkpoint SHA256 does not match its formal result.')
    for filename, recorded in configuration['material_hashes'].items():
        if sha256(filename) != recorded:
            raise ValueError('Training material changed: ' + filename)
    name = configuration['model_name']
    supported = {'MatrixSimRec', 'MatrixSimRecTeacher', 'MatrixMLPBPR',
                 'MatrixDirectAU', 'PaperBaseline'}
    if name not in supported or (name == 'PaperBaseline' and configuration['paper_model'] == 'neumf'):
        raise ValueError('This analysis requires a native model with factorized prediction embeddings.')
    configuration.update(device=torch.device(device), gpu='' if device == 'cpu' else '0',
                         model_path=str(checkpoint))
    args = SimpleNamespace(**configuration)
    utils.init_seed(args.random_seed)
    model_class = getattr(importlib.import_module('models.general.' + name), name)
    reader_class = getattr(importlib.import_module('helpers.' + model_class.reader), model_class.reader)
    corpus = reader_class(args)
    model = model_class(args, corpus).to(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    model.eval()
    return model, corpus, result, path


def prediction_embeddings(model, corpus):
    import torch
    with torch.no_grad():
        model.begin_evaluation()
        encoded = model._evaluation_embeddings
        if encoded is None or len(encoded) != 2:
            raise ValueError('Native evaluation did not expose a factorized embedding pair.')
        users, items = encoded
        if users.shape[0] == corpus.n_users and items.shape[0] == corpus.n_items:
            # ReChorus ID 0 is padding, not a real graph node.
            users, items = users[1:], items[1:]
        if (users.shape[0], items.shape[0]) != corpus.matrix_shape:
            raise ValueError('Prediction embedding dimensions do not match the original matrices.')
        user_ids = torch.arange(1, min(4, corpus.n_users), device=model.device)
        item_ids = torch.arange(1, min(6, corpus.n_items), device=model.device)
        feed = {'user_id': user_ids, 'item_id': item_ids[None].expand(len(user_ids), -1),
                'shared_candidates': True, 'phase': 'test', 'batch_size': len(user_ids)}
        actual = model(feed)['prediction']
        expected = users[user_ids - 1] @ items[item_ids - 1].T
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        error = float((actual - expected).abs().max())
        result = users.detach().cpu().numpy().copy(), items.detach().cpu().numpy().copy(), error
        model.end_evaluation()
    return result


def mad(values):
    """Mean cosine distance across every ordered off-diagonal sample pair."""
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        raise ValueError('MAD requires at least two nodes.')
    normalized = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    distances = 1. - normalized @ normalized.T
    return float((distances.sum() - np.trace(distances)) / (len(values) * (len(values) - 1)))


def provenance(task, result, result_path, corpus):
    return {'task': task, 'dataset': result['dataset'], 'model': result['model'],
            'rechorus_model': result['rechorus_model'], 'framework': 'ReChorus1.0',
            'result': str(result_path), 'result_sha256': sha256(result_path),
            'checkpoint_sha256': result['checkpoint_sha256'],
            'data_sha256': corpus.source_sha256,
            'training_material_sha256': result['configuration']['material_hashes'],
            'analysis_script_sha256': sha256(__file__),
            'created_at': datetime.now().astimezone().isoformat(timespec='seconds')}


def embeddings(options):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits
    for task in options.tasks:
        model, corpus, result, result_path = load_native(task, 'cpu')
        users, items, score_error = prediction_embeddings(model, corpus)
        output = Path(options.output) / task
        output.mkdir(parents=True, exist_ok=True)
        summary = provenance(task, result, result_path, corpus)
        summary.update(device='cpu', selection='largest training degree; ties use ascending original ID',
                       top_n=options.top_n, seed=options.seed, id_offset=1, padding_excluded=True,
                       native_forward_max_error=score_error,
                       representation='native evaluation prediction embeddings; teacher layer sum / student residual MLP output',
                       distance='off-diagonal cosine distance in original embedding space',
                       mad_dtype='float64', norm_floor=1e-12, tsne_init='pca',
                       tsne_learning_rate='auto', tsne_max_iter=1000,
                       perplexity=options.perplexity, kde_bandwidth='Scott',
                       limitation='Local explicitly defined representation protocol, not an exact recreation of unpublished Table 6 sampling.')
        for kind, values, degrees in [('users', users, corpus.train_matrix.getnnz(axis=1)),
                                      ('items', items, corpus.train_matrix.getnnz(axis=0))]:
            count = min(options.top_n, len(values))
            if count < 3 or not 0 < options.perplexity < count:
                raise ValueError('Require at least 3 selected nodes and 0 < perplexity < selected count.')
            ids = np.argsort(-degrees, kind='stable')[:count]
            selected = values[ids]
            with threadpool_limits(limits=options.threads):
                coordinates = TSNE(n_components=2, perplexity=options.perplexity,
                                   random_state=options.seed, init='pca', learning_rate='auto',
                                   max_iter=1000, n_jobs=options.threads).fit_transform(selected)
                kde = gaussian_kde(coordinates.T, bw_method='scott')
                x = np.linspace(coordinates[:, 0].min(), coordinates[:, 0].max(), 160)
                y = np.linspace(coordinates[:, 1].min(), coordinates[:, 1].max(), 160)
                xx, yy = np.meshgrid(x, y)
                density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
            distance = mad(selected)
            np.savez_compressed(output / f'{kind}_embeddings.npz', original_ids=ids,
                                native_ids=ids + 1, training_degrees=degrees[ids],
                                embeddings=selected, coordinates=coordinates)
            figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
            axes[0].scatter(coordinates[:, 0], coordinates[:, 1], s=5, alpha=.5)
            axes[1].contourf(xx, yy, density, levels=15, cmap='Blues')
            axes[0].set_title(f'{result["dataset"]} {result["model"]} {kind}: t-SNE')
            axes[1].set_title(f'KDE (Scott); original-space MAD={distance:.4f}')
            for axis in axes:
                axis.set_xticks([])
                axis.set_yticks([])
            figure.savefig(output / f'{kind}_tsne_kde.png', dpi=240)
            plt.close(figure)
            summary[kind] = {'node_count': count, 'embedding_dimension': int(values.shape[1]),
                             'mad': distance, 'minimum_training_degree': int(degrees[ids].min()),
                             'selected_original_ids_sha256': hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                             'kde_bandwidth_factor': float(kde.factor)}
        write_json(output / 'embedding_summary.json', summary)
        print(json.dumps({'task': task, 'users_mad': summary['users']['mad'],
                          'items_mad': summary['items']['mad'], 'output': str(output)}, ensure_ascii=False))


def timing(options):
    import numpy as np
    import torch
    loaded = [load_native(task, options.device) for task in options.tasks]
    corpus = loaded[0][1]
    if any(entry[1].source_sha256 != corpus.source_sha256 for entry in loaded):
        raise ValueError('All timed models must use exactly the same dataset splits.')
    ids = np.sort(corpus.eval_users['test'])[:options.users]
    if not len(ids):
        raise ValueError('No test users available.')
    item_chunk = options.item_chunk or corpus.n_items - 1

    def synchronize():
        if options.device == 'cuda':
            torch.cuda.synchronize()

    def one_pass(model):
        with torch.no_grad():
            synchronize()
            start = time.perf_counter()
            model.begin_evaluation()
            synchronize()
            encoded = time.perf_counter() - start
            start = time.perf_counter()
            for first in range(0, len(ids), options.batch):
                selected = ids[first:first + options.batch]
                native_users = torch.as_tensor(selected, device=model.device)
                best = torch.empty((len(selected), 0), device=model.device)
                for item_first in range(1, corpus.n_items, item_chunk):
                    item_end = min(item_first + item_chunk, corpus.n_items)
                    candidates = torch.arange(item_first, item_end, device=model.device)
                    feed = {'user_id': native_users, 'item_id': candidates[None].expand(len(selected), -1),
                            'shared_candidates': True, 'phase': 'test', 'batch_size': len(selected)}
                    scores = model(feed)['prediction']
                    mask = torch.as_tensor(corpus.train_matrix[selected - 1, item_first - 1:item_end - 1].toarray(),
                                           device=model.device, dtype=torch.bool)
                    scores = scores.masked_fill(mask, -torch.inf)
                    merged = torch.cat([best, scores], dim=1)
                    best = torch.topk(merged, min(options.k, merged.shape[1]), dim=1).values
            synchronize()
            ranked = time.perf_counter() - start
            model.end_evaluation()
        return {'encoding_seconds': encoded, 'ranking_seconds': ranked,
                'total_seconds': encoded + ranked}

    report = {'dataset': loaded[0][2]['dataset'], 'device': options.device,
              'debug': options.debug,
              'gpu': torch.cuda.get_device_name(0) if options.device == 'cuda' else None,
              'torch': torch.__version__, 'selected_native_user_ids': ids.tolist(),
              'selected_original_user_ids': (ids - 1).tolist(),
              'user_selection': 'first test users in ascending original ID order',
              'items': corpus.n_items - 1, 'batch': options.batch, 'item_chunk': item_chunk,
              'k': options.k, 'warmup': options.warmup, 'repeat': options.repeat,
              'timing_scope': 'full native begin_evaluation encoding; native forward for all real items, train-only mask construction and streaming top-K; excludes model/data loading',
              'synchronization': 'CUDA synchronize before and after each timed stage' if options.device == 'cuda' else 'synchronous CPU',
              'models': []}
    for task, (model, current_corpus, result, path) in zip(options.tasks, loaded):
        for _ in range(options.warmup):
            one_pass(model)
        samples = [one_pass(model) for _ in range(options.repeat)]
        entry = provenance(task, result, path, current_corpus)
        entry.update(samples=samples,
                     mean={key: float(np.mean([sample[key] for sample in samples])) for key in samples[0]},
                     sd={key: float(np.std([sample[key] for sample in samples], ddof=1))
                         if len(samples) > 1 else None for key in samples[0]})
        report['models'].append(entry)
    write_json(options.output, report)
    print(json.dumps({'output': str(options.output), 'models': len(loaded), 'device': options.device}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    embed = commands.add_parser('embeddings')
    embed.add_argument('--tasks', nargs='+', required=True)
    embed.add_argument('--top-n', type=int, default=1000)
    embed.add_argument('--seed', type=int, default=42)
    embed.add_argument('--perplexity', type=float, default=30.)
    embed.add_argument('--threads', type=int, default=2)
    embed.add_argument('--output', type=Path, default=ROOT / 'reports/native_analysis')
    bench = commands.add_parser('timing')
    bench.add_argument('--tasks', nargs='+', required=True)
    bench.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    bench.add_argument('--gpu', default='0')
    bench.add_argument('--users', type=int, default=1000)
    bench.add_argument('--batch', type=int, default=256)
    bench.add_argument('--item-chunk', type=int, default=8192)
    bench.add_argument('--k', type=int, default=20)
    bench.add_argument('--warmup', type=int, default=2)
    bench.add_argument('--repeat', type=int, default=5)
    bench.add_argument('--threads', type=int, default=2)
    bench.add_argument('--debug', action='store_true', help='Mark a small verification timing, not a formal benchmark.')
    bench.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    if options.threads < 1:
        parser.error('--threads must be positive.')
    if options.command == 'timing' and (min(options.users, options.batch, options.k, options.repeat) < 1
                                        or min(options.warmup, options.item_chunk) < 0):
        parser.error('Positive users/batch/k/repeat and nonnegative warmup/item-chunk are required.')
    os.environ['CUDA_VISIBLE_DEVICES'] = options.gpu if options.command == 'timing' and options.device == 'cuda' else ''
    os.environ['OMP_NUM_THREADS'] = str(options.threads)
    import torch
    torch.set_num_threads(options.threads)
    if options.command == 'embeddings':
        embeddings(options)
    elif options.device == 'cuda':
        with exclusive_cuda():
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable.')
            timing(options)
    else:
        timing(options)


if __name__ == '__main__':
    main()
