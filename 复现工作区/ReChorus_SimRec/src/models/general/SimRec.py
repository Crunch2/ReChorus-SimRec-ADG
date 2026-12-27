# -*- coding: UTF-8 -*-
"""Original SimRec objectives through ReChorus Reader, Dataset and Runner.

ReChorus reserves ID zero. Full-candidate objectives and random distillation
samples use actual IDs 1..N, corresponding to IDs 0..N-1 in the author code.
"""

import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from models.BaseModel import GeneralModel
from utils.simrec_losses import adaptive_weights, info_nce, log_negative, soft_label_cross_entropy


def _normalised_adjacency(user_num, item_num, train_clicked_set):
    users, items = [], []
    for user, clicked in train_clicked_set.items():
        users.extend([user] * len(clicked))
        items.extend(clicked)
    users = np.asarray(users, dtype=np.int64)
    items = np.asarray(items, dtype=np.int64) + user_num
    rows = np.concatenate([users, items])
    columns = np.concatenate([items, users])
    size = user_num + item_num
    adjacency = sp.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(size, size)).tocsr()
    adjacency = adjacency + sp.eye(size)
    degree = np.asarray(adjacency.sum(1)).reshape(-1)
    normalizer = sp.diags(degree ** -0.5)
    adjacency = (normalizer @ adjacency @ normalizer).tocoo()
    indices = torch.from_numpy(np.vstack([adjacency.row, adjacency.col]).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.tensor(adjacency.data, dtype=torch.float32),
                                  adjacency.shape).coalesce()


class TeacherEncoder(nn.Module):
    def __init__(self, user_num, item_num, emb_size, n_layers, norm_adj, device):
        super().__init__()
        self.user_emb = nn.Parameter(torch.empty(user_num, emb_size))
        self.item_emb = nn.Parameter(torch.empty(item_num, emb_size))
        self.n_layers = n_layers
        self.register_buffer('norm_adj', norm_adj.to(device), persistent=False)
        nn.init.xavier_uniform_(self.user_emb)
        nn.init.xavier_uniform_(self.item_emb)

    def forward(self, return_layers=False):
        embedding = torch.cat([self.user_emb, self.item_emb])
        layers = [embedding]
        for _ in range(self.n_layers):
            embedding = torch.sparse.mm(self.norm_adj, embedding)
            layers.append(embedding)
        final = torch.stack(layers).sum(0)
        if return_layers:
            return layers, final
        return final[:len(self.user_emb)], final[len(self.user_emb):]


class ResidualMLP(nn.Module):
    def __init__(self, emb_size, layers):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(emb_size, emb_size))
                                         for _ in range(layers)])
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)
        self.activation = nn.LeakyReLU(negative_slope=0.5)

    def forward(self, values):
        for weight in self.weights:
            values = self.activation(values @ weight) + values
        return values


class SimRecTeacher(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=32)
        parser.add_argument('--n_layers', type=int, default=4)
        parser.add_argument('--reg', type=float, default=1e-7)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size, self.n_layers, self.reg = args.emb_size, args.n_layers, args.reg
        graph = _normalised_adjacency(self.user_num, self.item_num, corpus.train_clicked_set)
        self.encoder = TeacherEncoder(self.user_num, self.item_num, self.emb_size,
                                      self.n_layers, graph, args.device)

    def forward(self, feed_dict):
        users, items = self.encoder()
        scores = (users[feed_dict['user_id']][:, None] * items[feed_dict['item_id']]).sum(-1)
        return {'prediction': scores}

    def loss(self, out_dict):
        predictions = out_dict['prediction']
        gap = predictions[:, :1] - predictions[:, 1:]
        ranking = -torch.log(gap.sigmoid() + 1e-8).mean()
        regularization = (self.encoder.user_emb[1:].square().sum()
                          + self.encoder.item_emb[1:].square().sum()) * self.reg
        return ranking + regularization


class SimRec(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'mlp_layers', 'n_layers', 'distill_batch']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=32)
        parser.add_argument('--mlp_layers', type=int, default=1)
        parser.add_argument('--n_layers', type=int, default=4)
        parser.add_argument('--teacher_path', required=True)
        parser.add_argument('--distill_batch', type=int, default=100000)
        parser.add_argument('--candidate_chunk', type=int, default=8192)
        parser.add_argument('--softreg', type=float, default=1.)
        parser.add_argument('--cdreg', type=float, default=.1)
        parser.add_argument('--screg', type=float, default=1.)
        parser.add_argument('--reg', type=float, default=1e-7)
        parser.add_argument('--tempsoft', type=float, default=.03)
        parser.add_argument('--tempcd', type=float, default=.1)
        parser.add_argument('--tempsc', type=float, default=1.)
        parser.add_argument('--adaptive_eps', type=float, default=.2)
        for name in ['l2_user', 'l2_item', 'l3_ui', 'l3_uu', 'l3_ii']:
            parser.add_argument('--' + name, type=float, default=1.)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        names = ['emb_size', 'mlp_layers', 'n_layers', 'distill_batch', 'candidate_chunk',
                 'softreg', 'cdreg', 'screg', 'reg', 'tempsoft', 'tempcd', 'tempsc',
                 'adaptive_eps', 'l2_user', 'l2_item', 'l3_ui', 'l3_uu', 'l3_ii']
        for name in names:
            setattr(self, name, getattr(args, name))
        if min(self.tempsoft, self.tempcd, self.tempsc) <= 0:
            raise ValueError('Temperatures must be positive.')
        if self.n_layers < 2 or self.mlp_layers < 1 or self.distill_batch < 1 or self.candidate_chunk < 0:
            raise ValueError('Invalid layer count, distillation size, or candidate chunk.')
        self.student_user = nn.Embedding(self.user_num, self.emb_size)
        self.student_item = nn.Embedding(self.item_num, self.emb_size)
        nn.init.xavier_uniform_(self.student_user.weight)
        nn.init.xavier_uniform_(self.student_item.weight)
        self.student_mlp = ResidualMLP(self.emb_size, self.mlp_layers)
        graph = _normalised_adjacency(self.user_num, self.item_num, corpus.train_clicked_set)
        self.teacher = TeacherEncoder(self.user_num, self.item_num, self.emb_size,
                                      self.n_layers, graph, args.device)
        self._load_teacher(args.teacher_path)
        self.teacher.requires_grad_(False)
        self._teacher_cache = None

    def _load_teacher(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        state = torch.load(path, map_location='cpu', weights_only=True)
        # Corrected teachers are native ReChorus state_dict checkpoints.
        self.teacher.load_state_dict({'user_emb': state['encoder.user_emb'],
                                      'item_emb': state['encoder.item_emb']}, strict=True)

    def _teacher_embeddings(self):
        if self._teacher_cache is None:
            with torch.no_grad():
                layers, final = self.teacher(return_layers=True)
                high = torch.stack(layers[2:]).sum(0)
                self._teacher_cache = (final[:self.user_num], final[self.user_num:],
                                       high[:self.user_num], high[self.user_num:])
        return self._teacher_cache

    def forward(self, feed_dict):
        raw_users, raw_items = self.student_user.weight, self.student_item.weight
        users, items = self.student_mlp(raw_users), self.student_mlp(raw_items)
        scores = (users[feed_dict['user_id']][:, None] * items[feed_dict['item_id']]).sum(-1)
        return {'prediction': scores, 'raw_users': raw_users, 'raw_items': raw_items,
                'users': users, 'items': items, 'user_id': feed_dict['user_id'],
                'positive_item': feed_dict['positive_item']}

    def loss(self, out_dict):
        raw_users, raw_items = out_dict['raw_users'], out_dict['raw_items']
        users, items = out_dict['users'], out_dict['items']
        batch_users, positives = out_dict['user_id'], out_dict['positive_item']
        unique_users, unique_items = torch.unique(batch_users), torch.unique(positives)
        teacher_users, teacher_items, high_users, high_items = self._teacher_embeddings()
        main_loss = -(users[batch_users] * items[positives]).sum(-1).mean()
        cd_loss = self.cdreg * (
            self.l2_user * info_nce(high_users, raw_users, unique_users, self.tempcd, self.candidate_chunk)
            + self.l2_item * info_nce(high_items, raw_items, unique_items, self.tempcd, self.candidate_chunk))
        random_users = torch.randint(1, self.user_num, (self.distill_batch,), device=users.device)
        first = torch.randint(1, self.item_num, (self.distill_batch,), device=users.device)
        second = torch.randint(1, self.item_num, (self.distill_batch,), device=users.device)
        teacher_gap = (teacher_users[random_users] * (teacher_items[first] - teacher_items[second])).sum(-1)
        student_gap = (users[random_users] * items[first]).sum(-1) - (users[random_users] * items[second]).sum(-1)
        soft_loss = self.softreg * soft_label_cross_entropy(teacher_gap, student_gap, self.tempsoft)
        representation_grad = torch.autograd.grad(cd_loss, (raw_users, raw_items), retain_graph=True)
        ranking_grad = torch.autograd.grad(soft_loss, (raw_users, raw_items), retain_graph=True)
        main_grad = torch.autograd.grad(main_loss, (raw_users, raw_items), retain_graph=True)
        user_weights = adaptive_weights(representation_grad[0][unique_users].detach(),
                                        ranking_grad[0][unique_users].detach(),
                                        main_grad[0][unique_users].detach(), self.adaptive_eps)
        item_weights = adaptive_weights(representation_grad[1][unique_items].detach(),
                                        ranking_grad[1][unique_items].detach(),
                                        main_grad[1][unique_items].detach(), self.adaptive_eps)
        ui = log_negative(users[unique_users], items[1:], self.tempsc, self.candidate_chunk)
        uu = log_negative(users[unique_users], users[1:], self.tempsc, self.candidate_chunk)
        ii = log_negative(items[unique_items], items[1:], self.tempsc, self.candidate_chunk)
        contrast = self.screg * (self.l3_ui * (ui * user_weights).mean()
                                + self.l3_uu * (uu * user_weights).mean()
                                + self.l3_ii * (ii * item_weights).mean())
        regularization = self.reg * (raw_users[1:].square().sum() + raw_items[1:].square().sum())
        self.last_losses = {'main': float(main_loss.detach()), 'representation': float(cd_loss.detach()),
                            'ranking': float(soft_loss.detach()), 'contrast': float(contrast.detach())}
        return main_loss + cd_loss + soft_loss + contrast + regularization

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            values = super()._get_feed_dict(index)
            values['positive_item'] = int(self.data['item_id'][index])
            return values
