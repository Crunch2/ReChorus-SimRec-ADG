"""Compare full-candidate evaluation shapes on an immutable formal checkpoint."""
import argparse
from datetime import datetime
import importlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from analyze_native import ROOT, exclusive_cuda, load_native, provenance, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--shapes', nargs='+', default=['128x8192', '128x65536', '256x65536'])
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(2)
    with exclusive_cuda():
        model, corpus, result, path = load_native(options.task, 'cuda')
        dataset = type(model).Dataset(model, corpus, 'dev')
        dataset.prepare()
        runner_class = getattr(importlib.import_module('helpers.' + model.runner), model.runner)
        baseline_ranks = None
        rows = []
        for shape in options.shapes:
            batch, chunk = map(int, shape.split('x'))
            args = SimpleNamespace(**result['configuration'])
            args.device = model.device
            args.control_file = ''
            args.eval_batch_size, args.eval_item_chunk = batch, chunk
            runner = runner_class(args)
            sums = {f'{metric}@{k}': 0. for metric in ['RECALL', 'NDCG'] for k in [20, 40]}
            ranked_batches = []
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for users, ranked in runner.predict(dataset, 40):
                ranked_batches.append(ranked)
                values = runner.metrics_from_ranked_items(users, ranked, corpus.dev_matrix,
                                                         [20, 40], ['Recall', 'NDCG'])
                for name, value in values.items():
                    sums[name] += value
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            metrics = {name: value / len(corpus.eval_users['dev']) for name, value in sums.items()}
            ranks = np.concatenate(ranked_batches)
            if baseline_ranks is None:
                baseline_ranks = ranks
                baseline_metrics = metrics
            rows.append({'shape': shape, 'seconds': elapsed, 'metrics': metrics,
                         'different_ranked_users': int(np.any(ranks != baseline_ranks, axis=1).sum()),
                         'max_metric_difference': max(abs(metrics[k] - baseline_metrics[k]) for k in metrics),
                         'peak_allocated_mb': torch.cuda.max_memory_allocated() / 1024 ** 2})
            print(json.dumps(rows[-1]), flush=True)
        report = provenance(options.task, result, path, corpus)
        report.update(status='completed', scope='all real items, all validation users, same mask and metrics',
                      created_at=datetime.now().astimezone().isoformat(), comparisons=rows,
                      note='GPU batch/block shapes can change floating point rounding and exact-score tie order.')
        write_json(options.output, report)


if __name__ == '__main__':
    main()
