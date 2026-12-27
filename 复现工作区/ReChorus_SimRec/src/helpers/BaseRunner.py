# -*- coding: UTF-8 -*-

import os
import gc
import torch
import torch.nn as nn
import logging
import json
import random
from pathlib import Path
import numpy as np
from time import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List

from utils import utils
from models.BaseModel import BaseModel


class BaseRunner(object):
    @staticmethod
    def parse_runner_args(parser):
        parser.add_argument('--epoch', type=int, default=200,
                            help='Number of epochs.')
        parser.add_argument('--check_epoch', type=int, default=1,
                            help='Check some tensors every check_epoch.')
        parser.add_argument('--test_epoch', type=int, default=-1,
                            help='Print test results every test_epoch (-1 means no print).')
        parser.add_argument('--early_stop', type=int, default=10,
                            help='The number of epochs when dev results drop continuously.')
        parser.add_argument('--lr', type=float, default=1e-3,
                            help='Learning rate.')
        parser.add_argument('--l2', type=float, default=0,
                            help='Weight decay in optimizer.')
        parser.add_argument('--batch_size', type=int, default=256,
                            help='Batch size during training.')
        parser.add_argument('--eval_batch_size', type=int, default=256,
                            help='Batch size during testing.')
        parser.add_argument('--optimizer', type=str, default='Adam',
                            help='optimizer: SGD, Adam, Adagrad, Adadelta')
        parser.add_argument('--num_workers', type=int, default=5,
                            help='Number of processors when prepare batches in DataLoader')
        parser.add_argument('--pin_memory', type=int, default=0,
                            help='pin_memory in DataLoader')
        parser.add_argument('--topk', type=str, default='5,10,20,50',
                            help='The number of items recommended to each user.')
        parser.add_argument('--metric', type=str, default='NDCG,HR',
                            help='metrics: NDCG, HR')
        parser.add_argument('--main_metric', default='', help='Validation metric used to select the checkpoint.')
        parser.add_argument('--resume', type=int, default=0, help='Resume model, optimizer, epoch and RNG from last.pt.')
        parser.add_argument('--control_file', default='', help='Queue control file for safe epoch checkpoint pauses.')
        parser.add_argument('--max_batches', type=int, default=0, help='Debug-only cap on batches per epoch.')
        return parser

    @staticmethod
    def evaluate_method(predictions: np.ndarray, topk: list, metrics: list) -> Dict[str, float]:
        """
        :param predictions: (-1, n_candidates) shape, the first column is the score for ground-truth item
        :param topk: top-K value list
        :param metrics: metric string list
        :return: a result dict, the keys are metric@topk
        """
        evaluations = dict()
        sort_idx = (-predictions).argsort(axis=1)
        gt_rank = np.argwhere(sort_idx == 0)[:, 1] + 1
        for k in topk:
            hit = (gt_rank <= k)
            for metric in metrics:
                key = '{}@{}'.format(metric, k)
                if metric == 'HR':
                    evaluations[key] = hit.mean()
                elif metric == 'NDCG':
                    evaluations[key] = (hit / np.log2(gt_rank + 1)).mean()
                else:
                    raise ValueError('Undefined evaluation metric: {}.'.format(metric))
        return evaluations

    def __init__(self, args):
        self.epoch = args.epoch
        self.check_epoch = args.check_epoch
        self.test_epoch = args.test_epoch
        self.early_stop = args.early_stop
        self.learning_rate = args.lr
        self.batch_size = args.batch_size
        self.eval_batch_size = args.eval_batch_size
        self.l2 = args.l2
        self.optimizer_name = args.optimizer
        self.num_workers = args.num_workers
        self.pin_memory = args.pin_memory
        self.topk = [int(x) for x in args.topk.split(',')]
        self.metrics = [m.strip().upper() for m in args.metric.split(',')]
        self.main_metric = '{}@{}'.format(self.metrics[0], self.topk[0])  # early stop based on main_metric
        self.main_metric = args.main_metric or self.main_metric
        self.selection_k = int(self.main_metric.split('@')[1])
        self.resume = bool(args.resume)
        self.control_file = Path(args.control_file) if args.control_file else None
        self.max_batches = args.max_batches
        self.configuration = {key: str(value) if isinstance(value, torch.device) else value
                              for key, value in vars(args).items()}
        self.best_epoch = None

        self.time = None  # will store [start_time, last_step_time]

    def _check_time(self, start=False):
        if self.time is None or start:
            self.time = [time()] * 2
            return self.time[0]
        tmp_time = self.time[1]
        self.time[1] = time()
        return self.time[1] - tmp_time

    def _build_optimizer(self, model):
        logging.info('Optimizer: ' + self.optimizer_name)
        optimizer = eval('torch.optim.{}'.format(self.optimizer_name))(
            model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
        return optimizer

    def pause_requested(self):
        if self.control_file is None:
            return False
        try:
            return json.loads(self.control_file.read_text(encoding='utf-8-sig')).get('action') == 'pause'
        except (OSError, json.JSONDecodeError):
            return False

    def train(self, data_dict: Dict[str, BaseModel.Dataset]):
        model = data_dict['train'].model
        checkpoint_path = Path(model.model_path).with_suffix('.last.pt')
        history, start_epoch = [], 0
        model.optimizer = self._build_optimizer(model)
        if self.resume and checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=model.device, weights_only=False)
            ignored = {'resume', 'epoch', 'control_file', 'log_file', 'model_path', 'load', 'device'}
            for key, value in checkpoint['configuration'].items():
                if key not in ignored and self.configuration.get(key) != value:
                    raise ValueError('Resume configuration changed: ' + key)
            model.load_state_dict(checkpoint['model'])
            model.optimizer.load_state_dict(checkpoint['optimizer'])
            history, start_epoch = checkpoint['history'], checkpoint['epoch']
            random.setstate(checkpoint['python_rng'])
            np.random.set_state(checkpoint['numpy_rng'])
            torch.set_rng_state(checkpoint['torch_rng'].cpu())
            if torch.cuda.is_available() and checkpoint['cuda_rng']:
                torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
            logging.info('Resuming after completed epoch %d', start_epoch)
        self._check_time(start=True)
        for epoch in range(start_epoch, self.epoch):
            if self.pause_requested():
                raise SystemExit(75)
            self._check_time()
            loss = self.fit(data_dict['train'], epoch=epoch + 1)
            training_time = self._check_time()
            if not np.isfinite(loss):
                raise FloatingPointError('Non-finite training loss.')
            dev = self.evaluate(data_dict['dev'], [self.selection_k], self.metrics)
            if not all(np.isfinite(value) for value in dev.values()):
                raise FloatingPointError('Non-finite validation metric.')
            selected = not history or dev[self.main_metric] > max(row['dev'][self.main_metric] for row in history)
            history.append({'epoch': epoch + 1, 'loss': loss, 'train_seconds': training_time, 'dev': dev})
            if selected:
                best_path = Path(model.model_path)
                temporary = best_path.with_suffix('.saving.pt')
                model.save_model(str(temporary))
                temporary.replace(best_path)
            payload = {'model': model.state_dict(), 'optimizer': model.optimizer.state_dict(),
                       'epoch': epoch + 1, 'history': history, 'configuration': self.configuration,
                       'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                       'torch_rng': torch.get_rng_state(),
                       'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
            temporary = checkpoint_path.with_suffix('.saving.pt')
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
            history_path = checkpoint_path.with_suffix('.json')
            history_path.write_text(json.dumps(history, indent=2), encoding='utf-8')
            logging.info('Epoch %d loss=%.6f [%.2f s] dev=(%s)%s', epoch + 1, loss,
                         training_time, utils.format_metric(dev), ' *' if selected else '')
            if self.pause_requested():
                raise SystemExit(75)
            if self.early_stop > 0 and self.eval_termination([row['dev'][self.main_metric] for row in history]):
                break
        if not history:
            raise RuntimeError('Training produced no completed epochs.')
        self.best_epoch = max(history, key=lambda row: row['dev'][self.main_metric])['epoch']
        model.load_model()
        logging.info('Best Iter(dev)=%d', self.best_epoch)

    def fit(self, dataset: BaseModel.Dataset, epoch=-1) -> float:
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        dataset.actions_before_epoch()  # must sample before multi thread start

        model.train()
        loss_lst = list()
        dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
                        collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
        for batch in tqdm(dl, leave=False, desc='Epoch {:<3}'.format(epoch), ncols=100, mininterval=1):
            if self.pause_requested():
                raise SystemExit(75)
            batch = utils.batch_to_gpu(batch, model.device)
            
            # randomly shuffle the items to avoid models remembering the first item being the target
            item_ids = batch['item_id']
            # for each row (sample), get random indices and shuffle the original items
            indices = torch.argsort(torch.rand(*item_ids.shape), dim=-1)                        
            batch['item_id'] = item_ids[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices]

            model.optimizer.zero_grad()
            out_dict = model(batch)

            # shuffle the predictions back so that the prediction scores match the original order (first item is the target)
            prediction = out_dict['prediction']
            restored_prediction = torch.zeros(*prediction.shape).to(prediction.device)
            # use the random indices to shuffle back
            restored_prediction[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices] = prediction   
            out_dict['prediction'] = restored_prediction

            loss = model.loss(out_dict)
            loss.backward()
            model.optimizer.step()
            loss_lst.append(loss.detach().cpu().data.numpy())
            if self.max_batches and len(loss_lst) >= self.max_batches:
                break
        return np.mean(loss_lst).item()

    def eval_termination(self, criterion: List[float]) -> bool:
        if len(criterion) > self.early_stop and utils.non_increasing(criterion[-self.early_stop:]):
            return True
        elif len(criterion) - criterion.index(max(criterion)) > self.early_stop:
            return True
        return False

    def evaluate(self, dataset: BaseModel.Dataset, topks: list, metrics: list) -> Dict[str, float]:
        """
        Evaluate the results for an input dataset.
        :return: result dict (key: metric@k)
        """
        predictions = self.predict(dataset)
        return self.evaluate_method(predictions, topks, metrics)

    def predict(self, dataset: BaseModel.Dataset) -> np.ndarray:
        """
        The returned prediction is a 2D-array, each row corresponds to all the candidates,
        and the ground-truth item poses the first.
        Example: ground-truth items: [1, 2], 2 negative items for each instance: [[3,4], [5,6]]
                 predictions like: [[1,3,4], [2,5,6]]
        """
        dataset.model.eval()
        predictions = list()
        dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False, num_workers=self.num_workers,
                        collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
        for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):            
            prediction = dataset.model(utils.batch_to_gpu(batch, dataset.model.device))['prediction']
            predictions.extend(prediction.cpu().data.numpy())
        predictions = np.array(predictions)

        if dataset.model.test_all:
            rows, cols = list(), list()
            for i, u in enumerate(dataset.data['user_id']):
                clicked_items = list(dataset.corpus.train_clicked_set[u] | dataset.corpus.residual_clicked_set[u])
                idx = list(np.ones_like(clicked_items) * i)
                rows.extend(idx)
                cols.extend(clicked_items)
            predictions[rows, cols] = -np.inf

        return predictions

    def print_res(self, dataset: BaseModel.Dataset) -> str:
        """
        Construct the final result string before/after training
        :return: test result string
        """
        result_dict = self.evaluate(dataset, self.topk, self.metrics)
        res_str = '(' + utils.format_metric(result_dict) + ')'
        return res_str
