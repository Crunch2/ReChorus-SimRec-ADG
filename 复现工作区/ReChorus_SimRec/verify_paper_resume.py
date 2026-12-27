"""CPU check of epoch-boundary Adam/RNG restore for the four stochastic ports."""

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


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])


def run_epoch(model, optimizer, epoch, batches):
    model.train()
    model.algorithm.start_epoch(epoch)
    losses = []
    for batch in batches:
        optimizer.zero_grad()
        loss = model.training_loss(batch)
        if not torch.isfinite(loss):
            raise AssertionError('Non-finite training loss.')
        loss.backward()
        model.algorithm.clip_gradients()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def main():
    torch.set_num_threads(1)
    matrix = sp.csr_matrix(np.array([
        [1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 0], [0, 0, 0, 1, 0, 1]], dtype=np.float32))
    corpus = SimpleNamespace(n_users=6, n_items=7, train_matrix=matrix)
    options = dict(device=torch.device('cpu'), model_path='', buffer=0, num_neg=1,
                   dropout=0, test_all=1, l2=0, emb_size=8, baseline_layers=2,
                   baseline_ssl=.1, baseline_temp=.2, baseline_proto=1e-6,
                   baseline_clusters=2, baseline_cluster_every=3, baseline_dropout=.2,
                   candidate_chunk=3, reg=1e-4, batch_size=3, random_seed=42)
    batches = [
        {'user_id': torch.tensor([1, 2, 4]), 'positive_item': torch.tensor([1, 2, 5]),
         'negative_item': torch.tensor([4, 5, 1])},
        {'user_id': torch.tensor([2, 3, 5]), 'positive_item': torch.tensor([3, 4, 6]),
         'negative_item': torch.tensor([1, 5, 2])},
    ]
    results = []
    for name in ('dgcf', 'stgcn', 'slrec', 'pinsage'):
        random.seed(73)
        np.random.seed(73)
        torch.manual_seed(73)
        args = SimpleNamespace(**options, paper_model=name)
        uninterrupted = PaperBaseline(args, corpus)
        optimizer = torch.optim.Adam(uninterrupted.customize_parameters(), lr=.001)
        run_epoch(uninterrupted, optimizer, 1, batches)
        checkpoint = copy.deepcopy(dict(model=uninterrupted.state_dict(),
                                        optimizer=optimizer.state_dict(), rng=rng_state()))
        expected_losses = run_epoch(uninterrupted, optimizer, 2, batches)
        expected_losses += run_epoch(uninterrupted, optimizer, 3, batches)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'last.pt'
            torch.save(checkpoint, path)
            restored_checkpoint = torch.load(path, weights_only=False)
            restored = PaperBaseline(args, corpus)
            restored.load_state_dict(restored_checkpoint['model'])
            restored_optimizer = torch.optim.Adam(restored.customize_parameters(), lr=.001)
            restored_optimizer.load_state_dict(restored_checkpoint['optimizer'])
            restore_rng(restored_checkpoint['rng'])
            actual_losses = run_epoch(restored, restored_optimizer, 2, batches)
            actual_losses += run_epoch(restored, restored_optimizer, 3, batches)
        if actual_losses != expected_losses:
            raise AssertionError((name, expected_losses, actual_losses))
        expected_parameters = dict(uninterrupted.named_parameters())
        parameter_error = 0.
        for key, value in restored.named_parameters():
            torch.testing.assert_close(value, expected_parameters[key], rtol=0, atol=0)
            parameter_error = max(parameter_error, float((value - expected_parameters[key]).abs().max().detach()))
        uninterrupted.eval()
        restored.eval()
        uninterrupted.begin_evaluation()
        restored.begin_evaluation()
        score_feed = {'user_id': torch.tensor([1, 3, 5]),
                      'item_id': torch.tensor([[1, 2, 3, 4, 5, 6]] * 3),
                      'shared_candidates': True}
        expected_scores = uninterrupted(score_feed)['prediction']
        actual_scores = restored(score_feed)['prediction']
        torch.testing.assert_close(actual_scores, expected_scores, rtol=0, atol=0)
        results.append(dict(model=name, status='passed', resumed_epochs=[2, 3],
                            dropout=.2, losses=actual_losses,
                            max_parameter_error=parameter_error, max_score_error=0.,
                            private_rng_saved=name in ('stgcn', 'pinsage')))
    output = ROOT / 'reports' / 'paper_baseline_resume_verification.json'
    output.write_text(json.dumps(dict(status='passed', device='cpu',
                                      checkpoint_boundary='after completed epoch 1',
                                      optimizer='Adam', models=results), indent=2), encoding='utf-8')
    print(output.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
