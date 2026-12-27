# -*- coding: UTF-8 -*-
"""Verify SimRecADG and MatrixSimRecADG equivalence, gating, and checkpoint buffers."""

import io
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from models.general.SimRec import SimRec, SimRecTeacher
from models.general.SimRecADG import SimRecADG, update_node_l1_gate
from models.general.MatrixSimRecADG import MatrixSimRecADG


def make_synthetic_corpus(n_users=16, n_items=20, seed=0):
    rng = np.random.default_rng(seed)
    clicked = {}
    rows, cols = [], []
    for u in range(1, n_users):
        chosen = rng.choice(np.arange(1, n_items), size=3, replace=False)
        clicked[u] = set(int(x) for x in chosen)
        for it in chosen:
            rows.append(u - 1)
            cols.append(int(it) - 1)
    mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                        shape=(n_users - 1, n_items - 1))
    return SimpleNamespace(
        n_users=n_users,
        n_items=n_items,
        train_clicked_set=clicked,
        residual_clicked_set={u: set() for u in range(1, n_users)},
        data_df={'train': {'user_id': np.array(rows) + 1, 'item_id': np.array(cols) + 1}},
        train_matrix=mat,
        dev_matrix=mat,
        test_matrix=mat,
        eval_users={'dev': np.arange(1, n_users), 'test': np.arange(1, n_users)},
    )


def make_base_args(teacher_path, device, **overrides):
    cfg = dict(
        model_path='',
        device=device,
        buffer=1,
        num_neg=1,
        dropout=0.0,
        test_all=0,
        emb_size=8,
        mlp_layers=1,
        n_layers=2,
        teacher_path=str(teacher_path),
        distill_batch=64,
        candidate_chunk=8,
        softreg=1.0,
        cdreg=0.1,
        screg=1.0,
        reg=1e-7,
        tempsoft=0.03,
        tempcd=0.1,
        tempsc=1.0,
        adaptive_eps=0.2,
        l2_user=1.0,
        l2_item=1.0,
        l3_ui=1.0,
        l3_uu=1.0,
        l3_ii=1.0,
        epoch=100,
        l1_min_ratio=0.05,
        l1_gate_min=0.2,
        l1_gate_momentum=0.9,
        smooth_kappa=2.0,
        gated_mlp=1,
        sphere_mode=0,
        cosine_temp=0.2,
        sphere_l1_weight=0.5,
        sphere_l1_temp=0.1,
        sphere_unif_weight=0.2,
        sphere_unif_temp=0.5,
        surpass_beta=0.0,
        teacher_val_score=0.0,
        frontier_ratio=0.0,
        frontier_pool=16,
        main_metric='NDCG@20',
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def test_degeneracy(corpus, teacher_path, device):
    base_args = make_base_args(teacher_path, device)
    adg_args = make_base_args(
        teacher_path, device,
        l1_min_ratio=1.0, l1_gate_min=1.0, smooth_kappa=0.0, gated_mlp=0, sphere_mode=0,
    )
    torch.manual_seed(123)
    base_model = SimRec(base_args, corpus).to(device)
    torch.manual_seed(123)
    adg_model = SimRecADG(adg_args, corpus).to(device)
    # Match parameters identically.
    adg_model.load_state_dict(base_model.state_dict(), strict=False)

    feed = {
        'user_id': torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device),
        'item_id': torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long, device=device),
        'positive_item': torch.tensor([1, 3, 5, 7], dtype=torch.long, device=device),
    }

    torch.manual_seed(999)
    base_model.zero_grad()
    base_loss = base_model.loss(base_model(feed))
    base_loss.backward()

    torch.manual_seed(999)
    adg_model.zero_grad()
    adg_loss = adg_model.loss(adg_model(feed))
    adg_loss.backward()

    loss_diff = abs(float(base_loss.detach() - adg_loss.detach()))
    max_grad_diff = 0.0
    base_params = dict(base_model.named_parameters())
    adg_params = dict(adg_model.named_parameters())
    assert set(base_params) == set(adg_params), 'Parameter sets differ under gated_mlp=0.'
    for name in base_params:
        g0 = base_params[name].grad
        g1 = adg_params[name].grad
        if g0 is None and g1 is None:
            continue
        diff = float((g0 - g1).abs().max().detach())
        max_grad_diff = max(max_grad_diff, diff)

    assert loss_diff < 1e-6, f'Loss mismatch: {loss_diff}'
    assert max_grad_diff < 1e-6, f'Gradient mismatch: {max_grad_diff}'
    print(f'[PASS] degeneracy: loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e}')


def test_schedule_and_gate(corpus, teacher_path, device):
    args = make_base_args(teacher_path, device, epoch=100, l1_min_ratio=0.05, l1_gate_min=0.2, l1_gate_momentum=0.9)
    model = SimRecADG(args, corpus).to(device)

    model._epoch_step.fill_(1)
    s1 = model._epoch_l1_scale()
    model._epoch_step.fill_(50)
    s50 = model._epoch_l1_scale()
    model._epoch_step.fill_(100)
    s100 = model._epoch_l1_scale()
    assert math.isclose(s1, 1.0, abs_tol=1e-9), f'Epoch 1 scale={s1}'
    assert 0.05 < s50 < 1.0, f'Epoch 50 scale={s50}'
    assert math.isclose(s100, 0.05, abs_tol=1e-9), f'Epoch 100 scale={s100}'

    # Verify update_node_l1_gate directionality.
    gate = torch.ones(5, device=device)
    g_main = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],   # aligned
        [1.0, 0.0],   # orthogonal
        [1.0, 0.0],   # opposite
        [1.0, 0.0],   # partial conflict
    ], device=device)
    g_rank = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],   # cos=+1 -> target 1.0
        [0.0, 1.0],   # cos=0  -> target 1.0
        [-1.0, 0.0],  # cos=-1 -> target 0.2
        [-0.5, math.sqrt(0.75)],  # cos=-0.5 -> target 0.6
    ], device=device)
    idx = torch.tensor([1, 2, 3, 4], device=device)
    update_node_l1_gate(gate, idx, g_rank, g_main, gate_min=0.2, momentum=0.5)
    assert math.isclose(float(gate[1]), 1.0, abs_tol=1e-6), gate
    assert math.isclose(float(gate[2]), 1.0, abs_tol=1e-6), gate
    assert math.isclose(float(gate[3]), 0.6, abs_tol=1e-6), gate   # 0.5*1 + 0.5*0.2
    assert math.isclose(float(gate[4]), 0.8, abs_tol=1e-6), gate   # 0.5*1 + 0.5*0.6
    # Iterate opposite conflict to check floor convergence.
    for _ in range(40):
        update_node_l1_gate(gate, torch.tensor([3], device=device), g_rank, g_main, gate_min=0.2, momentum=0.5)
    assert math.isclose(float(gate[3]), 0.2, abs_tol=1e-5), gate
    print(f'[PASS] schedule_and_gate: s1={s1:.3f} s50={s50:.3f} s100={s100:.3f}, converged_opp={float(gate[3]):.6f}')


def test_matrix_and_resume(corpus, teacher_path, device):
    args = make_base_args(teacher_path, device, epoch=10)
    model = MatrixSimRecADG(args, corpus).to(device)
    feed = {
        'user_id': torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device),
        'item_id': torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long, device=device),
        'positive_item': torch.tensor([1, 3, 5, 7], dtype=torch.long, device=device),
    }

    # Check 3 consecutive steps including autograd safety with in-place EMA gate updates.
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(3):
        model.step_epoch()
        opt.zero_grad()
        loss = model.loss(model(feed))
        assert torch.isfinite(loss), f'Non-finite loss at step {step}: {loss}'
        loss.backward()
        opt.step()

    # Check state_dict buffer save/load roundtrip.
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    restored = MatrixSimRecADG(args, corpus).to(device)
    restored.load_state_dict(torch.load(buf, map_location=device, weights_only=True))
    assert int(restored._epoch_step.item()) == 3
    assert torch.allclose(restored.user_l1_gate, model.user_l1_gate)
    assert torch.allclose(restored.item_l1_gate, model.item_l1_gate)
    # Check evaluation cache path.
    restored.begin_evaluation()
    pred = restored({
        'user_id': torch.tensor([1, 2], device=device),
        'item_id': torch.arange(1, corpus.n_items, device=device)[None, :].expand(2, -1),
        'shared_candidates': True,
    })['prediction']
    restored.end_evaluation()
    assert pred.shape == (2, corpus.n_items - 1) and torch.isfinite(pred).all()
    print(f'[PASS] matrix_and_resume: epoch_step={int(restored._epoch_step.item())}, '
          f'user_gate_mean={float(restored.user_l1_gate[1:].mean()):.4f}, '
          f'item_gate_mean={float(restored.item_l1_gate[1:].mean()):.4f}')


def test_sphere_mode(corpus, teacher_path, device):
    args = make_base_args(
        teacher_path, device,
        epoch=10, l1_min_ratio=1.0, l1_gate_min=0.2, smooth_kappa=2.0, gated_mlp=0,
        sphere_mode=1, cosine_temp=0.2, sphere_l1_weight=0.5, sphere_l1_temp=0.1,
        sphere_unif_weight=0.2, sphere_unif_temp=0.5,
    )
    model = MatrixSimRecADG(args, corpus).to(device)
    feed = {
        'user_id': torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device),
        'item_id': torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long, device=device),
        'positive_item': torch.tensor([1, 3, 5, 7], dtype=torch.long, device=device),
    }
    out = model(feed)
    u_norms = out['users'][1:].norm(dim=-1)
    i_norms = out['items'][1:].norm(dim=-1)
    assert torch.allclose(u_norms, torch.ones_like(u_norms), atol=1e-5), f'Bad user norms: {u_norms}'
    assert torch.allclose(i_norms, torch.ones_like(i_norms), atol=1e-5), f'Bad item norms: {i_norms}'

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(2):
        model.step_epoch()
        opt.zero_grad()
        loss = model.loss(model(feed))
        assert torch.isfinite(loss), f'Non-finite sphere loss at step {step}: {loss}'
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f'Non-finite grad for {name}'
        opt.step()

    # Check teacher soft labels are not heavily saturated in sphere mode.
    tu, ti, _, _ = model._teacher_embeddings()
    tsu, tsi = model._teacher_sphere_embeddings(tu, ti)
    ru = torch.randint(1, corpus.n_users, (1024,), device=device)
    i1 = torch.randint(1, corpus.n_items, (1024,), device=device)
    i2 = torch.randint(1, corpus.n_items, (1024,), device=device)
    t_gap = (tsu[ru] * (tsi[i1] - tsi[i2])).sum(-1)
    probs = (t_gap / args.sphere_l1_temp).sigmoid()
    sat = float(((probs > 0.99) | (probs < 0.01)).float().mean())
    assert sat < 0.5, f'Unexpected teacher saturation in sphere mode: {sat}'

    # Check begin_evaluation caches unit-norm embeddings and scores in [-1, 1].
    model.begin_evaluation()
    eu, ei = model._evaluation_embeddings
    assert torch.allclose(eu[1:].norm(dim=-1), torch.ones(corpus.n_users - 1, device=device), atol=1e-5)
    assert torch.allclose(ei[1:].norm(dim=-1), torch.ones(corpus.n_items - 1, device=device), atol=1e-5)
    pred = model({
        'user_id': torch.tensor([1, 2], device=device),
        'item_id': torch.arange(1, corpus.n_items, device=device)[None, :].expand(2, -1),
        'shared_candidates': True,
    })['prediction']
    model.end_evaluation()
    assert pred.shape == (2, corpus.n_items - 1) and float(pred.abs().max()) <= 1.0001
    print(f'[PASS] sphere_mode: norm_ok, finite_loss={float(loss.detach()):.4f}, '
          f'teacher_sat={sat:.3f}, max_abs_score={float(pred.abs().max()):.4f}')


def test_surpass_and_frontier(corpus, teacher_path, device):
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / 'best.pt'
        history_path = model_path.with_suffix('.last.json')
        teacher_val = 0.05
        args = make_base_args(
            teacher_path, device,
            model_path=str(model_path),
            epoch=10, l1_min_ratio=0.02, l1_gate_min=1.0, smooth_kappa=2.0,
            gated_mlp=0, sphere_mode=0, surpass_beta=10.0, teacher_val_score=teacher_val,
            frontier_ratio=0.3, frontier_pool=16, distill_batch=100,
        )
        model = MatrixSimRecADG(args, corpus).to(device)

        # 1. Below/at teacher validation -> scale == 1.0
        history_path.write_text(json.dumps([{'epoch': 1, 'dev': {'NDCG@20': 0.045}}]), encoding='utf-8')
        model.step_epoch()
        s_below = model._epoch_l1_scale()
        assert math.isclose(s_below, 1.0, abs_tol=1e-7), s_below

        # 2. +20% above teacher validation -> exp(-2.0) ≈ 0.135335
        history_path.write_text(json.dumps([{'epoch': 2, 'dev': {'NDCG@20': 0.06}}]), encoding='utf-8')
        model.step_epoch()
        s_mid = model._epoch_l1_scale()
        assert math.isclose(s_mid, math.exp(-2.0), rel_tol=1e-5), s_mid

        # 3. +50% above teacher validation -> floor 0.02
        history_path.write_text(json.dumps([{'epoch': 3, 'dev': {'NDCG@20': 0.075}}]), encoding='utf-8')
        model.step_epoch()
        s_floor = model._epoch_l1_scale()
        assert math.isclose(s_floor, 0.02, abs_tol=1e-7), s_floor

        # 4. Persistence in state_dict
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        restored = MatrixSimRecADG(args, corpus).to(device)
        restored.load_state_dict(torch.load(buf, map_location=device, weights_only=True))
        assert math.isclose(restored._epoch_l1_scale(), 0.02, abs_tol=1e-7)

        # 5. Frontier sampling shape, gap >= 0, finite loss & grads
        tu, ti, _, _ = model._teacher_embeddings()
        u_all, i_all, j_all, gap_all = model._sample_ranking_triplets(tu, ti, device)
        assert u_all.shape == (100,) and i_all.shape == (100,) and j_all.shape == (100,) and gap_all.shape == (100,)
        frontier_gaps = gap_all[70:]
        assert torch.all(frontier_gaps >= -1e-6), f'Negative frontier gap: {frontier_gaps.min()}'

        feed = {
            'user_id': torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device),
            'item_id': torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long, device=device),
            'positive_item': torch.tensor([1, 3, 5, 7], dtype=torch.long, device=device),
        }
        model.zero_grad()
        loss = model.loss(model(feed))
        assert torch.isfinite(loss), f'Non-finite v2 loss: {loss}'
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f'Non-finite grad for {name}'
        print(f'[PASS] surpass_and_frontier: below={s_below:.3f} mid={s_mid:.4f} floor={s_floor:.3f}, '
              f'frontier_min_gap={float(frontier_gaps.min()):.4f}, loss={float(loss.detach()):.4f}')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    corpus = make_synthetic_corpus()
    with tempfile.TemporaryDirectory() as tmp:
        teacher_path = Path(tmp) / 'teacher.pt'
        teacher = SimRecTeacher(
            SimpleNamespace(model_path='', device=device, buffer=1, num_neg=1, dropout=0.0, test_all=0,
                            emb_size=8, n_layers=2, reg=1e-7),
            corpus,
        ).to(device)
        torch.save(teacher.state_dict(), teacher_path)
        test_degeneracy(corpus, teacher_path, device)
        test_schedule_and_gate(corpus, teacher_path, device)
        test_matrix_and_resume(corpus, teacher_path, device)
        test_sphere_mode(corpus, teacher_path, device)
        test_surpass_and_frontier(corpus, teacher_path, device)
    print(f'ALL CHECKS PASSED on device={device}')


if __name__ == '__main__':
    main()
