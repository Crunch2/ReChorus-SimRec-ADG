# -*- coding: UTF-8 -*-
"""SimRecADG: SimRec with adaptive ranking distillation gating and cosine decay."""

import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.general.SimRec import SimRec
from utils.simrec_losses import info_nce, log_negative


def soft_label_cross_entropy_vec(teacher_scores, student_scores, temperature):
    """Per-triplet soft-label cross-entropy matching simrec_losses."""
    target = (teacher_scores / temperature).sigmoid()
    probability = (student_scores / temperature).sigmoid()
    return -(target * (probability + 1e-8).log()
             + (1.0 - target) * (1.0 - probability + 1e-8).log())


def smooth_adaptive_weights(first, second, main, epsilon, kappa):
    """Smoothly adjust contrastive weights inside [1 - epsilon, 1 + epsilon]."""
    combined = first + second
    first, second, combined, main = [F.normalize(value, dim=-1)
                                     for value in (first, second, combined, main)]
    distillation_similarity = (first * second).sum(-1)
    main_similarity = (combined * main).sum(-1)
    if kappa <= 0:
        return torch.where(main_similarity <= distillation_similarity, 1 + epsilon, 1 - epsilon)
    delta = distillation_similarity - main_similarity
    return 1.0 + epsilon * torch.tanh(kappa * delta)


class GatedResidualMLP(nn.Module):
    """Residual projection with learnable positive gates starting at 1.0."""

    def __init__(self, emb_size, layers):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(emb_size, emb_size))
                                         for _ in range(layers)])
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)
        # 2 * sigmoid(0) == 1.0 matches SimRec's residual scale at initialization.
        self.res_logits = nn.Parameter(torch.zeros(layers))
        self.activation = nn.LeakyReLU(negative_slope=0.5)

    def forward(self, values):
        gates = 2.0 * torch.sigmoid(self.res_logits)
        for idx, weight in enumerate(self.weights):
            values = values + gates[idx] * self.activation(values @ weight)
        return values


@torch.no_grad()
def update_node_l1_gate(gate_buf, indices, g_rank, g_main, gate_min, momentum):
    """Lower a node's L1 gate via EMA when its L1 gradient opposes the main gradient."""
    if indices.numel() == 0:
        return
    r_slice = g_rank[indices]
    m_slice = g_main[indices]
    valid = (r_slice.norm(dim=-1) > 1e-12) & (m_slice.norm(dim=-1) > 1e-12)
    if not valid.any():
        return
    v_idx = indices[valid]
    cos = (F.normalize(r_slice[valid], dim=-1) * F.normalize(m_slice[valid], dim=-1)).sum(-1)
    target = 1.0 - (1.0 - gate_min) * F.relu(-cos)
    gate_buf[v_idx] = momentum * gate_buf[v_idx] + (1.0 - momentum) * target


class SimRecADG(SimRec):
    extra_log_args = ['emb_size', 'mlp_layers', 'n_layers', 'distill_batch',
                      'l1_min_ratio', 'l1_gate_min', 'l1_gate_momentum',
                      'smooth_kappa', 'gated_mlp', 'sphere_mode',
                      'cosine_temp', 'sphere_l1_weight', 'sphere_l1_temp',
                      'sphere_unif_weight', 'sphere_unif_temp',
                      'surpass_beta', 'teacher_val_score',
                      'frontier_ratio', 'frontier_pool']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--l1_min_ratio', type=float, default=0.05,
                            help='Final ratio for L1 decay (1.0 disables cosine decay).')
        parser.add_argument('--l1_gate_min', type=float, default=0.2,
                            help='Lower bound for per-node L1 conflict gate (1.0 disables gating).')
        parser.add_argument('--l1_gate_momentum', type=float, default=0.9,
                            help='EMA momentum for updating per-node L1 gates.')
        parser.add_argument('--smooth_kappa', type=float, default=2.0,
                            help='Sharpness for smooth tanh L3 weight (<=0 uses step rule).')
        parser.add_argument('--gated_mlp', type=int, default=1,
                            help='1 uses GatedResidualMLP, 0 keeps vanilla ResidualMLP.')
        parser.add_argument('--sphere_mode', type=int, default=0,
                            help='1 normalizes student/teacher outputs onto the unit sphere.')
        parser.add_argument('--cosine_temp', type=float, default=0.2,
                            help='Temperature for main and UI terms when sphere_mode=1.')
        parser.add_argument('--sphere_l1_weight', type=float, default=0.5,
                            help='Weight for cosine-calibrated L1 when sphere_mode=1.')
        parser.add_argument('--sphere_l1_temp', type=float, default=0.1,
                            help='Temperature for cosine-calibrated L1 soft labels.')
        parser.add_argument('--sphere_unif_weight', type=float, default=0.2,
                            help='Weight for UU and II uniformity terms when sphere_mode=1.')
        parser.add_argument('--sphere_unif_temp', type=float, default=0.5,
                            help='Temperature for UU and II uniformity terms when sphere_mode=1.')
        parser.add_argument('--surpass_beta', type=float, default=0.0,
                            help='Decay rate for teacher-surpassing L1 release (<=0 disables).')
        parser.add_argument('--teacher_val_score', type=float, default=0.0,
                            help='Teacher validation score; <=0 reads <teacher_path>.results.json.')
        parser.add_argument('--frontier_ratio', type=float, default=0.0,
                            help='Fraction of L1 pairs using uniform-user top-2 frontier sampling.')
        parser.add_argument('--frontier_pool', type=int, default=16,
                            help='Random candidate pool size per user for frontier sampling.')
        return SimRec.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.l1_min_ratio = float(args.l1_min_ratio)
        self.l1_gate_min = float(args.l1_gate_min)
        self.l1_gate_momentum = float(args.l1_gate_momentum)
        self.smooth_kappa = float(args.smooth_kappa)
        self.gated_mlp = int(args.gated_mlp)
        self.sphere_mode = int(args.sphere_mode)
        self.cosine_temp = float(args.cosine_temp)
        self.sphere_l1_weight = float(args.sphere_l1_weight)
        self.sphere_l1_temp = float(args.sphere_l1_temp)
        self.sphere_unif_weight = float(args.sphere_unif_weight)
        self.sphere_unif_temp = float(args.sphere_unif_temp)
        self.surpass_beta = float(args.surpass_beta)
        self.frontier_ratio = float(args.frontier_ratio)
        self.frontier_pool = int(args.frontier_pool)
        self.main_metric = getattr(args, 'main_metric', '') or 'NDCG@20'
        if not 0.0 < self.l1_min_ratio <= 1.0:
            raise ValueError('l1_min_ratio must lie in (0, 1].')
        if not 0.0 < self.l1_gate_min <= 1.0:
            raise ValueError('l1_gate_min must lie in (0, 1].')
        if not 0.0 <= self.l1_gate_momentum < 1.0:
            raise ValueError('l1_gate_momentum must lie in [0, 1).')
        if self.gated_mlp not in (0, 1):
            raise ValueError('gated_mlp must be 0 or 1.')
        if self.sphere_mode not in (0, 1):
            raise ValueError('sphere_mode must be 0 or 1.')
        if min(self.cosine_temp, self.sphere_l1_temp, self.sphere_unif_temp) <= 0.0:
            raise ValueError('Hyperspherical temperatures must be positive.')
        if self.sphere_l1_weight < 0.0 or self.sphere_unif_weight < 0.0:
            raise ValueError('Hyperspherical weights must be non-negative.')
        if self.surpass_beta < 0.0:
            raise ValueError('surpass_beta must be non-negative.')
        if not 0.0 <= self.frontier_ratio <= 1.0:
            raise ValueError('frontier_ratio must lie in [0, 1].')
        if self.frontier_pool < 2:
            raise ValueError('frontier_pool must be at least 2.')
        t_val = float(getattr(args, 'teacher_val_score', 0.0))
        if t_val > 0.0:
            self.teacher_val_score = t_val
        elif self.surpass_beta > 0.0:
            t_res_path = Path(args.teacher_path).with_suffix('.results.json')
            if not t_res_path.is_file():
                raise ValueError(f'Missing teacher results file for surpass_beta: {t_res_path}')
            data = json.loads(t_res_path.read_text(encoding='utf-8-sig'))
            val_score = data.get('validation', {}).get(self.main_metric)
            if not isinstance(val_score, (int, float)) or val_score <= 0.0:
                raise ValueError(f'Invalid teacher validation {self.main_metric} in {t_res_path}')
            self.teacher_val_score = float(val_score)
        else:
            self.teacher_val_score = 0.0
        if self.gated_mlp:
            self.student_mlp = GatedResidualMLP(self.emb_size, self.mlp_layers)
        self.total_epochs = max(int(getattr(args, 'epoch', 100)), 1)
        # Persistent buffers are saved and restored with model state_dict.
        self.register_buffer('_epoch_step', torch.tensor(0, dtype=torch.long))
        self.register_buffer('_l1_release_scale', torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer('user_l1_gate', torch.ones(self.user_num, dtype=torch.float32))
        self.register_buffer('item_l1_gate', torch.ones(self.item_num, dtype=torch.float32))
        self._teacher_sphere_cache = None

    def _encode_student(self):
        raw_users, raw_items = self.student_user.weight, self.student_item.weight
        users, items = self.student_mlp(raw_users), self.student_mlp(raw_items)
        if self.sphere_mode:
            users = F.normalize(users + 1e-8, p=2, dim=-1)
            items = F.normalize(items + 1e-8, p=2, dim=-1)
        return raw_users, raw_items, users, items

    def _teacher_sphere_embeddings(self, teacher_users, teacher_items):
        if self._teacher_sphere_cache is None:
            with torch.no_grad():
                self._teacher_sphere_cache = (
                    F.normalize(teacher_users + 1e-8, p=2, dim=-1),
                    F.normalize(teacher_items + 1e-8, p=2, dim=-1),
                )
        return self._teacher_sphere_cache

    def forward(self, feed_dict):
        raw_users, raw_items, users, items = self._encode_student()
        scores = (users[feed_dict['user_id']][:, None] * items[feed_dict['item_id']]).sum(-1)
        return {'prediction': scores, 'raw_users': raw_users, 'raw_items': raw_items,
                'users': users, 'items': items, 'user_id': feed_dict['user_id'],
                'positive_item': feed_dict['positive_item']}

    def step_epoch(self):
        self._epoch_step.add_(1)
        if self.surpass_beta > 0.0 and self.model_path:
            history_path = Path(self.model_path).with_suffix('.last.json')
            if history_path.is_file():
                try:
                    history = json.loads(history_path.read_text(encoding='utf-8-sig'))
                except (OSError, json.JSONDecodeError):
                    return
                if isinstance(history, list):
                    vals = [
                        float(row['dev'][self.main_metric])
                        for row in history
                        if isinstance(row, dict) and self.main_metric in row.get('dev', {})
                    ]
                    if vals:
                        best_val = max(vals)
                        excess = max(0.0, (best_val - self.teacher_val_score) / self.teacher_val_score)
                        scale = max(self.l1_min_ratio, math.exp(-self.surpass_beta * excess))
                        self._l1_release_scale.fill_(scale)

    def _epoch_l1_scale(self):
        if self.surpass_beta > 0.0:
            return float(self._l1_release_scale.item())
        if self.l1_min_ratio >= 1.0 or self.total_epochs <= 1:
            return 1.0
        epoch_idx = max(int(self._epoch_step.item()), 1)
        progress = min(max((epoch_idx - 1) / float(self.total_epochs - 1), 0.0), 1.0)
        return self.l1_min_ratio + (1.0 - self.l1_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    @torch.no_grad()
    def _sample_ranking_triplets(self, teacher_users, teacher_items, device):
        """Sample uniform triplets and optional uniform-user top-2 frontier pairs."""
        if self.frontier_ratio <= 0.0 or self.item_num <= 2:
            random_users = torch.randint(1, self.user_num, (self.distill_batch,), device=device)
            first = torch.randint(1, self.item_num, (self.distill_batch,), device=device)
            second = torch.randint(1, self.item_num, (self.distill_batch,), device=device)
            teacher_gap = (teacher_users[random_users] * (teacher_items[first] - teacher_items[second])).sum(-1)
            return random_users, first, second, teacher_gap

        frontier_total = int(round(self.distill_batch * self.frontier_ratio))
        uniform_total = self.distill_batch - frontier_total
        u_parts, i_parts, j_parts, g_parts = [], [], [], []
        if uniform_total > 0:
            u_unif = torch.randint(1, self.user_num, (uniform_total,), device=device)
            i_unif = torch.randint(1, self.item_num, (uniform_total,), device=device)
            j_unif = torch.randint(1, self.item_num, (uniform_total,), device=device)
            g_unif = (teacher_users[u_unif] * (teacher_items[i_unif] - teacher_items[j_unif])).sum(-1)
            u_parts.append(u_unif)
            i_parts.append(i_unif)
            j_parts.append(j_unif)
            g_parts.append(g_unif)

        if frontier_total > 0:
            # Sample users uniformly so low-degree users are not starved.
            u_f = torch.randint(1, self.user_num, (frontier_total,), device=device)
            i_f = torch.empty(frontier_total, dtype=torch.long, device=device)
            j_f = torch.empty(frontier_total, dtype=torch.long, device=device)
            g_f = torch.empty(frontier_total, dtype=teacher_users.dtype, device=device)
            chunk = 4096
            for start in range(0, frontier_total, chunk):
                end = min(frontier_total, start + chunk)
                m = end - start
                u_slice = u_f[start:end]
                cand = torch.randint(1, self.item_num, (m, self.frontier_pool), device=device)
                scores = torch.bmm(teacher_items[cand], teacher_users[u_slice].unsqueeze(-1)).squeeze(-1)
                top2 = torch.topk(scores, k=2, dim=-1)
                idx2 = top2.indices
                i_f[start:end] = cand.gather(1, idx2[:, :1]).squeeze(1)
                j_f[start:end] = cand.gather(1, idx2[:, 1:2]).squeeze(1)
                g_f[start:end] = top2.values[:, 0] - top2.values[:, 1]
            u_parts.append(u_f)
            i_parts.append(i_f)
            j_parts.append(j_f)
            g_parts.append(g_f)

        return torch.cat(u_parts), torch.cat(i_parts), torch.cat(j_parts), torch.cat(g_parts)

    def loss(self, out_dict):
        raw_users, raw_items = out_dict['raw_users'], out_dict['raw_items']
        users, items = out_dict['users'], out_dict['items']
        batch_users, positives = out_dict['user_id'], out_dict['positive_item']
        unique_users, unique_items = torch.unique(batch_users), torch.unique(positives)
        teacher_users, teacher_items, high_users, high_items = self._teacher_embeddings()

        if self.sphere_mode:
            main_loss = -(users[batch_users] * items[positives]).sum(-1).mean() / self.cosine_temp
        else:
            main_loss = -(users[batch_users] * items[positives]).sum(-1).mean()
        cd_loss = self.cdreg * (
            self.l2_user * info_nce(high_users, raw_users, unique_users, self.tempcd, self.candidate_chunk)
            + self.l2_item * info_nce(high_items, raw_items, unique_items, self.tempcd, self.candidate_chunk))

        gamma = self._epoch_l1_scale()
        if self.sphere_mode:
            t_u, t_i = self._teacher_sphere_embeddings(teacher_users, teacher_items)
            random_users, first, second, teacher_gap = self._sample_ranking_triplets(t_u, t_i, users.device)
            student_gap = (users[random_users] * (items[first] - items[second])).sum(-1)
            soft_vec = soft_label_cross_entropy_vec(teacher_gap, student_gap, self.sphere_l1_temp)
            l1_weight = self.sphere_l1_weight * gamma
        else:
            random_users, first, second, teacher_gap = self._sample_ranking_triplets(
                teacher_users, teacher_items, users.device
            )
            student_gap = (users[random_users] * items[first]).sum(-1) - (users[random_users] * items[second]).sum(-1)
            soft_vec = soft_label_cross_entropy_vec(teacher_gap, student_gap, self.tempsoft)
            l1_weight = self.softreg * gamma
        if self.l1_gate_min < 1.0:
            # Clone detached weights so in-place EMA updates below never affect autograd.
            pair_gate = (0.5 * (self.user_l1_gate[random_users]
                                + 0.5 * (self.item_l1_gate[first] + self.item_l1_gate[second]))).detach().clone()
            soft_loss = l1_weight * (pair_gate * soft_vec).mean()
        else:
            soft_loss = l1_weight * soft_vec.mean()

        representation_grad = torch.autograd.grad(cd_loss, (raw_users, raw_items), retain_graph=True)
        ranking_grad = torch.autograd.grad(soft_loss, (raw_users, raw_items), retain_graph=True)
        main_grad = torch.autograd.grad(main_loss, (raw_users, raw_items), retain_graph=True)

        if self.l1_gate_min < 1.0:
            update_node_l1_gate(self.user_l1_gate, unique_users,
                                ranking_grad[0].detach(), main_grad[0].detach(),
                                self.l1_gate_min, self.l1_gate_momentum)
            update_node_l1_gate(self.item_l1_gate, unique_items,
                                ranking_grad[1].detach(), main_grad[1].detach(),
                                self.l1_gate_min, self.l1_gate_momentum)

        user_weights = smooth_adaptive_weights(
            representation_grad[0][unique_users].detach(),
            ranking_grad[0][unique_users].detach(),
            main_grad[0][unique_users].detach(),
            self.adaptive_eps, self.smooth_kappa,
        )
        item_weights = smooth_adaptive_weights(
            representation_grad[1][unique_items].detach(),
            ranking_grad[1][unique_items].detach(),
            main_grad[1][unique_items].detach(),
            self.adaptive_eps, self.smooth_kappa,
        )
        if self.sphere_mode:
            ui = log_negative(users[unique_users], items[1:], self.cosine_temp, self.candidate_chunk)
            uu = log_negative(users[unique_users], users[1:], self.sphere_unif_temp, self.candidate_chunk)
            ii = log_negative(items[unique_items], items[1:], self.sphere_unif_temp, self.candidate_chunk)
            contrast = (self.l3_ui * (ui * user_weights).mean()
                        + self.sphere_unif_weight * (
                            self.l3_uu * (uu * user_weights).mean()
                            + self.l3_ii * (ii * item_weights).mean()))
        else:
            ui = log_negative(users[unique_users], items[1:], self.tempsc, self.candidate_chunk)
            uu = log_negative(users[unique_users], users[1:], self.tempsc, self.candidate_chunk)
            ii = log_negative(items[unique_items], items[1:], self.tempsc, self.candidate_chunk)
            contrast = self.screg * (self.l3_ui * (ui * user_weights).mean()
                                     + self.l3_uu * (uu * user_weights).mean()
                                     + self.l3_ii * (ii * item_weights).mean())
        regularization = self.reg * (raw_users[1:].square().sum() + raw_items[1:].square().sum())
        self.last_losses = {
            'main': float(main_loss.detach()),
            'representation': float(cd_loss.detach()),
            'ranking': float(soft_loss.detach()),
            'contrast': float(contrast.detach()),
            'l1_scale': float(gamma),
            'user_gate_mean': float(self.user_l1_gate[1:].mean()),
            'item_gate_mean': float(self.item_l1_gate[1:].mean()),
        }
        return main_loss + cd_loss + soft_loss + contrast + regularization

    class Dataset(SimRec.Dataset):
        def actions_before_epoch(self):
            super().actions_before_epoch()
            self.model.step_epoch()
