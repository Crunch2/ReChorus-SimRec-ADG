"""Compare the ReChorus port against the existing verified SimRec implementation."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / 'SimRec' / 'methods' / 'SimRec'
sys.path.insert(0, str(ROOT / 'src'))
from models.general.SimRec import SimRec, _normalised_adjacency


def main():
    options = dict(device=torch.device('cpu'), model_path='', buffer=0, num_neg=1, dropout=0,
                   test_all=0, emb_size=4, latdim=4, mlp_layers=1, n_layers=4, gnn_layer=4,
                   distill_batch=31, topRange=31, candidate_chunk=3, softreg=.3, cdreg=.2,
                   screg=.4, reg=1e-5, tempsoft=.3, tempcd=.4, tempsc=.7,
                   adaptive_eps=.2, l2_user=1., l2_item=1., l3_ui=1., l3_uu=1., l3_ii=1.,
                   user=5, item=6, data='gowalla', teacher_model=None, numerics='faithful', teacher_cache='on', partition_backend='analytic',
                   skip_zero_weight_losses=False)
    sys.path.insert(0, str(ORIGINAL))
    saved_argv, sys.argv = sys.argv, [sys.argv[0]]
    import Params
    sys.argv = saved_argv
    Params.args = SimpleNamespace(**options)
    import Model as original
    from DataHandler import DataHandler
    clicked = {1: {1, 2}, 2: {2, 3}, 3: {1, 5}, 4: {4, 6}, 5: {2, 6}}
    corpus = SimpleNamespace(n_users=6, n_items=7, train_clicked_set=clicked)
    matrix = sp.dok_matrix((5, 6), dtype=np.float32)
    for user, items in clicked.items():
        for item in items:
            matrix[user - 1, item - 1] = 1
    graph = DataHandler().makeTorchAdj(matrix.tocoo()).double()
    new_graph = _normalised_adjacency(6, 7, clicked).double().to_dense()
    actual_indices = torch.tensor(list(range(1, 6)) + list(range(7, 13)))
    torch.testing.assert_close(new_graph[actual_indices][:, actual_indices], graph.to_dense(), rtol=0, atol=0)
    torch.manual_seed(171)
    teacher = original.LightGCN().double().requires_grad_(False)
    source = original.Model(teacher).double()
    users = torch.tensor([0, 1, 1, 3, 4])
    positives = torch.tensor([0, 1, 2, 5, 1])
    negatives = torch.tensor([4, 4, 4, 2, 3])
    results = []
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / 'teacher.pt'
        teacher_users = torch.cat([torch.zeros(1, 4), teacher.uEmbeds.detach()])
        teacher_items = torch.cat([torch.zeros(1, 4), teacher.iEmbeds.detach()])
        torch.save({'encoder.user_emb': teacher_users, 'encoder.item_emb': teacher_items}, checkpoint)
        options['teacher_path'] = str(checkpoint)
        model = SimRec(SimpleNamespace(**options), corpus).double()
        with torch.no_grad():
            model.student_user.weight[1:].copy_(source.student.uEmbeds)
            model.student_item.weight[1:].copy_(source.student.iEmbeds)
            model.student_mlp.weights[0].copy_(source.student.MLP.W)
        optimizer = torch.optim.Adam(source.student.parameters())
        variants = {'full': {}, 'no_l1': {'softreg': 0.}, 'no_l2': {'cdreg': 0.},
                    'no_l3': {'screg': 0.}, 'no_adaptive': {'adaptive_eps': 0.}}
        for variant, changes in variants.items():
            for name in ['softreg', 'cdreg', 'screg', 'adaptive_eps']:
                value = changes.get(name, options[name])
                setattr(Params.args, name, value)
                setattr(model, name, value)
            optimizer.zero_grad()
            model.zero_grad()
            torch.manual_seed(391)
            expected, _ = source.calcLoss(graph, users, positives, negatives, optimizer)
            optimizer.zero_grad()
            expected.backward()
            reference_grads = [parameter.grad.clone() for parameter in source.student.parameters()]
            batch = {'user_id': users + 1, 'positive_item': positives + 1,
                     'item_id': torch.stack([negatives + 1, positives + 1], dim=1),
                     'batch_size': len(users)}
            torch.manual_seed(391)
            actual = model.loss(model(batch))
            actual.backward()
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
            actual_grads = [model.student_user.weight.grad[1:], model.student_item.weight.grad[1:],
                            model.student_mlp.weights[0].grad]
            for actual_grad, expected_grad in zip(actual_grads, reference_grads):
                torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-8, atol=1e-9)
            results.append({'variant': variant, 'loss': float(actual.detach()),
                            'loss_absolute_error': float((actual - expected).abs().detach()),
                            'max_gradient_error': max(float((a - b).abs().max())
                                                      for a, b in zip(actual_grads, reference_grads))})
    destination = ROOT / 'reports' / 'faithfulness_verification.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps({'status': 'passed', 'dtype': 'float64', 'cases': results},
                                      ensure_ascii=False, indent=2), encoding='utf-8')
    print(destination.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
