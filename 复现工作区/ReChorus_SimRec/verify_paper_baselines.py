"""Check ReChorus ID mapping, source losses, gradients, scores and state reload."""

import copy
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from models.general.PaperBaseline import PaperBaseline


def reset_randomness():
    random.seed(73)
    np.random.seed(73)
    torch.manual_seed(73)


def main():
    matrix = sp.csr_matrix(np.array([
        [1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 0], [0, 0, 0, 1, 0, 1]], dtype=np.float32))
    corpus = SimpleNamespace(n_users=6, n_items=7, train_matrix=matrix)
    options = dict(device=torch.device('cpu'), model_path='', buffer=0, num_neg=1,
                   dropout=0, test_all=1, l2=0, emb_size=8, baseline_layers=2,
                   baseline_ssl=.1, baseline_temp=.2, baseline_proto=1e-6,
                   baseline_clusters=2, baseline_cluster_every=3, baseline_dropout=0.,
                   candidate_chunk=3, reg=1e-4, batch_size=3, random_seed=42)
    users = torch.tensor([1, 2, 4])
    positives = torch.tensor([1, 2, 5])
    negatives = torch.tensor([4, 5, 1])
    candidates = torch.tensor([[1, 3, 5], [2, 3, 6], [1, 4, 5]])
    feed = {'user_id': users, 'positive_item': positives, 'negative_item': negatives}
    results = []
    for name in PaperBaseline.supported_models:
        reset_randomness()
        args = SimpleNamespace(**options, paper_model=name)
        model = PaperBaseline(args, corpus)
        model.train()
        model.algorithm.start_epoch(1)
        initial_state = copy.deepcopy(model.state_dict())
        reset_randomness()
        expected, _ = model.algorithm.training_loss(users - 1, positives - 1, negatives - 1)
        expected.backward()
        reference_grads = {key: value.grad.clone() for key, value in model.named_parameters()
                           if value.grad is not None}
        model.zero_grad()
        model.load_state_dict(initial_state)
        reset_randomness()
        actual = model.training_loss(feed)
        actual.backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        errors = []
        for key, value in model.named_parameters():
            if key in reference_grads:
                torch.testing.assert_close(value.grad, reference_grads[key], rtol=0, atol=0)
                errors.append(float((value.grad - reference_grads[key]).abs().max()))
        model.eval()
        model.begin_evaluation()
        scores = model({'user_id': users, 'item_id': candidates})['prediction']
        if name == 'neumf':
            expected_scores = model.algorithm.core((users - 1)[:, None].expand_as(candidates), candidates - 1)
        else:
            encoded = model.algorithm.encode()
            expected_scores = (encoded[0][users - 1][:, None] * encoded[1][candidates - 1]).sum(-1)
        torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
        model.end_evaluation()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'state.pt'
            torch.save(model.state_dict(), checkpoint)
            restored = PaperBaseline(args, corpus)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            restored.eval()
            restored.begin_evaluation()
            restored_scores = restored({'user_id': users, 'item_id': candidates})['prediction']
            torch.testing.assert_close(restored_scores, scores, rtol=0, atol=0)
            restored.end_evaluation()
        results.append({'model': name, 'status': 'passed', 'loss': float(actual.detach()),
                        'loss_error': float((actual - expected).abs().detach()),
                        'max_gradient_error': max(errors), 'score_reload_error': 0.})
    if 'Params' in sys.modules:
        raise AssertionError('Original global Params was imported.')
    output = ROOT / 'reports' / 'paper_baseline_adapter_verification.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({'status': 'passed', 'device': 'cpu',
                                  'original_params_imported': False, 'models': results}, indent=2), encoding='utf-8')
    print(output.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
