"""Streaming full-candidate, multi-positive evaluation for SimRec matrices."""

import logging
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from helpers.BaseRunner import BaseRunner


class MatrixRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        parser = BaseRunner.parse_runner_args(parser)
        parser.add_argument('--eval_item_chunk', type=int, default=8192,
                            help='Candidate block width. All real items are still evaluated.')
        parser.add_argument('--validation_every', type=int, default=3,
                            help='Score validation at epochs 1, 1+interval, ... and the final epoch.')
        parser.set_defaults(topk='20,40', metric='Recall,NDCG', main_metric='NDCG@20',
                            eval_batch_size=128)
        return parser

    def __init__(self, args):
        super().__init__(args)
        self.eval_item_chunk = args.eval_item_chunk
        self.validation_every = args.validation_every
        self._inside_training = False
        self._current_epoch = None
        self._cached_validation = None
        self._last_scored_epoch = None
        self.last_evaluation_reused = False
        if min(self.eval_item_chunk, self.eval_batch_size, self.validation_every) < 1:
            raise ValueError('Evaluation user batch size and item chunk must be positive.')
        if self.validation_every > 1 and self.early_stop > 0:
            raise ValueError('Use --early_stop 0 when --validation_every is greater than 1.')

    def train(self, data_dict):
        self._inside_training = True
        try:
            return super().train(data_dict)
        finally:
            self._inside_training = False

    def fit(self, dataset, epoch=-1):
        self._current_epoch = epoch
        return super().fit(dataset, epoch=epoch)

    @staticmethod
    def metrics_from_ranked_items(user_ids, ranked_items, positives, topks, metrics):
        """Return sums of per-user metrics, preserving original SimRec definitions."""
        requested = [metric.upper() for metric in metrics]
        if any(metric not in {'RECALL', 'NDCG', 'HR'} for metric in requested):
            raise ValueError('MatrixRunner supports Recall, NDCG and HR.')
        totals = {f'{metric}@{k}': 0. for metric in requested for k in topks}
        for user, ranking in zip(user_ids, ranked_items):
            row = int(user) - 1
            targets = positives.indices[positives.indptr[row]:positives.indptr[row + 1]] + 1
            if not len(targets):
                raise ValueError('Evaluation user has no positives in the requested split.')
            relevant = np.isin(ranking, targets)
            for k in topks:
                matches = relevant[:k]
                hits = int(matches.sum())
                for metric in requested:
                    if metric == 'RECALL':
                        value = hits / len(targets)
                    elif metric == 'HR':
                        value = float(hits > 0)
                    else:
                        discount = 1. / np.log2(np.arange(len(matches)) + 2)
                        dcg = float(np.dot(matches, discount))
                        ideal = float((1. / np.log2(np.arange(min(k, len(targets))) + 2)).sum())
                        value = dcg / ideal
                    totals[f'{metric}@{k}'] += value
        return totals

    def predict(self, dataset, topk=None):
        """Yield (native user IDs, ranked native item IDs), one user batch at a time.

        All real item IDs 1..N are scored via the model's forward function.
        Training edges alone are masked. No user-item score table is retained.
        """
        model, corpus = dataset.model, dataset.corpus
        users = corpus.eval_users[dataset.phase]
        width = min(topk or max(self.topk), corpus.n_items - 1)
        if width < 1:
            raise ValueError('Matrix evaluation requires at least one real item.')
        was_training = model.training
        model.eval()
        begin = getattr(model, 'begin_evaluation', None)
        end = getattr(model, 'end_evaluation', None)
        try:
            with torch.no_grad():
                if begin is not None:
                    begin()
                for first in range(0, len(users), self.eval_batch_size):
                    if self.pause_requested():
                        raise SystemExit(75)
                    user_ids = users[first:first + self.eval_batch_size]
                    native_users = torch.as_tensor(user_ids, dtype=torch.long, device=model.device)
                    best_scores = torch.empty((len(user_ids), 0), device=model.device)
                    best_items = torch.empty((len(user_ids), 0), dtype=torch.long, device=model.device)
                    for item_first in range(1, corpus.n_items, self.eval_item_chunk):
                        item_end = min(item_first + self.eval_item_chunk, corpus.n_items)
                        items = torch.arange(item_first, item_end, device=model.device)
                        item_ids = items[None, :].expand(len(user_ids), -1)
                        batch = {'user_id': native_users, 'item_id': item_ids,
                                 'positive_item': item_ids[:, 0], 'batch_size': len(user_ids),
                                 'phase': dataset.phase, 'shared_candidates': True}
                        scores = model(batch)['prediction']
                        if scores.shape != item_ids.shape:
                            raise ValueError('Model prediction shape does not match candidate item IDs.')
                        if not torch.isfinite(scores).all():
                            raise FloatingPointError('Non-finite model scores during full-item evaluation.')
                        scores = scores.clone()
                        for index, user in enumerate(user_ids):
                            row = int(user) - 1
                            clicked = corpus.train_matrix.indices[
                                corpus.train_matrix.indptr[row]:corpus.train_matrix.indptr[row + 1]] + 1
                            masked = clicked[(clicked >= item_first) & (clicked < item_end)]
                            if len(masked):
                                positions = torch.as_tensor(masked - item_first, device=model.device)
                                scores[index, positions] = -torch.inf
                        merged_scores = torch.cat([best_scores, scores], dim=1)
                        merged_items = torch.cat([best_items, item_ids], dim=1)
                        best_scores, positions = torch.topk(merged_scores, min(width, merged_scores.shape[1]), dim=1)
                        best_items = merged_items.gather(1, positions)
                    yield user_ids.copy(), best_items.cpu().numpy()
        finally:
            if end is not None:
                end()
            model.train(was_training)

    def evaluate(self, dataset, topks, metrics):
        training_validation = self._inside_training and dataset.phase == 'dev'
        scheduled = ((self._current_epoch - 1) % self.validation_every == 0
                     or self._current_epoch == self.epoch) if training_validation else True
        metadata_path = (Path(dataset.model.model_path).with_suffix('.validation.json')
                         if training_validation else None)
        if training_validation and not scheduled:
            if self._cached_validation is None:
                # A resumed run may start between actual validation epochs.
                history_path = Path(dataset.model.model_path).with_suffix('.last.json')
                if history_path.exists():
                    history = json.loads(history_path.read_text(encoding='utf-8'))
                    if history:
                        self._cached_validation = history[-1]['dev']
                        if metadata_path.exists():
                            recorded = json.loads(metadata_path.read_text(encoding='utf-8'))
                            previous = [row['epoch'] for row in recorded['evaluations']
                                        if row['epoch'] <= history[-1]['epoch']]
                            self._last_scored_epoch = max(previous) if previous else None
            if self._cached_validation is not None:
                self.last_evaluation_reused = True
                self.last_evaluation_seconds = 0.
                logging.info('Epoch %d reuses validation scored at epoch %s; no new evaluation',
                             self._current_epoch, self._last_scored_epoch)
                return dict(self._cached_validation)
        result = self._evaluate_full(dataset, topks, metrics)
        self.last_evaluation_reused = False
        if training_validation:
            self._cached_validation = dict(result)
            self._last_scored_epoch = self._current_epoch
            recorded = {'validation_every': self.validation_every, 'evaluations': []}
            if metadata_path.exists():
                recorded = json.loads(metadata_path.read_text(encoding='utf-8'))
            recorded['evaluations'] = [row for row in recorded['evaluations']
                                       if row['epoch'] != self._current_epoch]
            recorded['evaluations'].append({'epoch': self._current_epoch,
                                            'seconds': self.last_evaluation_seconds,
                                            'metrics': result})
            recorded['evaluations'].sort(key=lambda row: row['epoch'])
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = metadata_path.with_suffix('.saving.json')
            temporary.write_text(json.dumps(recorded, indent=2), encoding='utf-8')
            temporary.replace(metadata_path)
        return result

    def _evaluate_full(self, dataset, topks, metrics):
        if any(k < 1 for k in topks):
            raise ValueError('Top-K values must be positive.')
        start = perf_counter()
        users = dataset.corpus.eval_users[dataset.phase]
        if not len(users):
            raise ValueError('Evaluation split has no users with positive interactions.')
        totals = {f'{metric.upper()}@{k}': 0. for metric in metrics for k in topks}
        predictions = self.predict(dataset, max(topks))
        try:
            for user_ids, ranked_items in predictions:
                values = self.metrics_from_ranked_items(user_ids, ranked_items,
                                                       dataset.corpus.matrices[dataset.phase], topks, metrics)
                for name, value in values.items():
                    totals[name] += value
        finally:
            predictions.close()
        result = {name: total / len(users) for name, total in totals.items()}
        self.last_evaluation_seconds = perf_counter() - start
        logging.info('Full-item %s evaluation: users=%d items=%d mask=train_only elapsed=%.3fs',
                     dataset.phase, len(users), dataset.corpus.n_items - 1, self.last_evaluation_seconds)
        return result
