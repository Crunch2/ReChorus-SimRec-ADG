# -*- coding: UTF-8 -*-
"""SimRecPlus: Smooth gradient-aligned and hard-frontier-distilled SimRec student."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.general.SimRec import SimRec
from utils.simrec_losses import info_nce, log_negative, soft_label_cross_entropy


def smooth_adaptive_weights(first, second, main, epsilon, kappa):
    """Smoothly modulate contrastive weights within [1 - epsilon, 1 + epsilon]."""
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
    """Residual projection with strictly positive bounded per-layer gates initialized at 1.0."""

    def __init__(self, emb_size, layers):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(emb_size, emb_size))
                                         for _ in range(layers)])
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)
        # 2 * sigmoid(0) == 1.0 preserves exact SimRec residual scale at step zero.
        self.res_logits = nn.Parameter(torch.zeros(layers))
        self.activation = nn.LeakyReLU(negative_slope=0.5)

    def forward(self, values):
        gates = 2.0 * torch.sigmoid(self.res_logits)
        for idx, weight in enumerate(self.weights):
            values = values + gates[idx] * self.activation(values @ weight)
        return values


class SimRecPlus(SimRec):
    extra_log_args = ['emb_size', 'mlp_layers', 'n_layers', 'distill_batch',
                      'hard_ratio', 'smooth_kappa']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--hard_ratio', type=float, default=0.5,
                            help='Fraction of distillation pairs focused on teacher-scored hard frontiers.')
        parser.add_argument('--hard_pool', type=int, default=16,
                            help='Random candidate pool size per anchor when mining hard distractors.')
        parser.add_argument('--smooth_kappa', type=float, default=2.0,
                            help='Sharpness of smooth tanh gradient-alignment modulation; <=0 uses step.')
        return SimRec.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.hard_ratio = float(args.hard_ratio)
        self.hard_pool = int(args.hard_pool)
        self.smooth_kappa = float(args.smooth_kappa)
        if not 0.0 <= self.hard_ratio <= 1.0:
            raise ValueError('hard_ratio must lie in [0, 1].')
        if self.hard_pool < 2:
            raise ValueError('hard_pool must be at least 2.')
        # Replace fixed residual MLP cleanly without altering base SimRec files.
        self.student_mlp = GatedResidualMLP(self.emb_size, self.mlp_layers)

    @torch.no_grad()
    def _sample_distillation_triplets(self, batch_users, positives, teacher_users, teacher_items):
        device = batch_users.device
        hard_total = int(round(self.distill_batch * self.hard_ratio))
        if self.item_num <= 2 or batch_users.numel() == 0:
            hard_total = 0
        uniform_total = self.distill_batch - hard_total

        u_parts, i_parts, j_parts, gap_parts = [], [], [], []
        if uniform_total > 0:
            u_unif = torch.randint(1, self.user_num, (uniform_total,), device=device)
            i_unif = torch.randint(1, self.item_num, (uniform_total,), device=device)
            j_unif = torch.randint(1, self.item_num, (uniform_total,), device=device)
            t_gap = (teacher_users[u_unif] * (teacher_items[i_unif] - teacher_items[j_unif])).sum(-1)
            u_parts.append(u_unif)
            i_parts.append(i_unif)
            j_parts.append(j_unif)
            gap_parts.append(t_gap)

        if hard_total > 0:
            n_frontier = hard_total // 2
            anchor_idx = torch.randint(0, batch_users.numel(), (hard_total,), device=device)
            u_hard = batch_users[anchor_idx]
            p_hard = positives[anchor_idx]
            first_hard = torch.empty(hard_total, dtype=torch.long, device=device)
            second_hard = torch.empty(hard_total, dtype=torch.long, device=device)
            gap_hard = torch.empty(hard_total, dtype=teacher_users.dtype, device=device)
            chunk = 4096
            for start in range(0, hard_total, chunk):
                end = min(hard_total, start + chunk)
                m = end - start
                u_slice = u_hard[start:end]
                p_slice = p_hard[start:end]
                cand = torch.randint(1, self.item_num, (m, self.hard_pool), device=device)
                scores = torch.bmm(teacher_items[cand], teacher_users[u_slice].unsqueeze(-1)).squeeze(-1)

                front_len = max(0, min(end, n_frontier) - start)
                if front_len > 0:
                    top2 = torch.topk(scores[:front_len], k=2, dim=-1).indices
                    c1 = cand[:front_len].gather(1, top2[:, :1]).squeeze(1)
                    c2 = cand[:front_len].gather(1, top2[:, 1:2]).squeeze(1)
                    s1 = scores[:front_len].gather(1, top2[:, :1]).squeeze(1)
                    s2 = scores[:front_len].gather(1, top2[:, 1:2]).squeeze(1)
                    first_hard[start:start + front_len] = c1
                    second_hard[start:start + front_len] = c2
                    gap_hard[start:start + front_len] = s1 - s2

                pos_off = front_len
                if pos_off < m:
                    masked_scores = scores[pos_off:].masked_fill(
                        cand[pos_off:] == p_slice[pos_off:].unsqueeze(1), -1e9
                    )
                    top1 = masked_scores.argmax(dim=-1, keepdim=True)
                    distractor = cand[pos_off:].gather(1, top1).squeeze(1)
                    u_pos = u_slice[pos_off:]
                    pos_items = p_slice[pos_off:]
                    raw_gap = (teacher_users[u_pos]
                               * (teacher_items[pos_items] - teacher_items[distractor])).sum(-1)
                    # Floor at zero so a noisy teacher never instructs ranking a true positive below a distractor.
                    first_hard[start + pos_off:end] = pos_items
                    second_hard[start + pos_off:end] = distractor
                    gap_hard[start + pos_off:end] = raw_gap.clamp(min=0.0)

            u_parts.append(u_hard)
            i_parts.append(first_hard)
            j_parts.append(second_hard)
            gap_parts.append(gap_hard)

        return (torch.cat(u_parts), torch.cat(i_parts),
                torch.cat(j_parts), torch.cat(gap_parts))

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

        u_all, first_all, second_all, teacher_gap = self._sample_distillation_triplets(
            batch_users, positives, teacher_users, teacher_items
        )
        student_gap = (users[u_all] * items[first_all]).sum(-1) - (users[u_all] * items[second_all]).sum(-1)
        soft_loss = self.softreg * soft_label_cross_entropy(teacher_gap, student_gap, self.tempsoft)

        representation_grad = torch.autograd.grad(cd_loss, (raw_users, raw_items), retain_graph=True)
        ranking_grad = torch.autograd.grad(soft_loss, (raw_users, raw_items), retain_graph=True)
        main_grad = torch.autograd.grad(main_loss, (raw_users, raw_items), retain_graph=True)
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
