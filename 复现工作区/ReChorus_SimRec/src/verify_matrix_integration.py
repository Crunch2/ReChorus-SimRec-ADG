"""Check matrix IDs, full-candidate streaming metrics, masks and graph topology."""

import argparse
import ast
import gc
import json
from pathlib import Path
import pickle
import random
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import torch

from helpers.MatrixReader import MatrixReader
from helpers.MatrixRunner import MatrixRunner
from models.general.SimRec import _normalised_adjacency
from models.general.MatrixSimRecTeacher import MatrixSimRecTeacher


class FixedScores(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer('values', values)
        self.device = torch.device('cpu')
        self.calls = 0
        self.model_path = ''

    def forward(self, batch):
        self.calls += 1
        return {'prediction': self.values[batch['user_id'][:, None], batch['item_id']]}


def original_metric_function():
    source = Path(__file__).resolve().parents[2] / 'SimRec' / 'methods' / 'SimRec' / 'Main.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Coach')
    function = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == 'calcRes')
    namespace = {'np': np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(source), 'exec'), namespace)
    return namespace, namespace['calcRes']


def synthetic_checks():
    train = sp.coo_matrix((np.ones(2), ([0, 1], [0, 1])), shape=(3, 6)).tocsr()
    dev = sp.coo_matrix((np.ones(3), ([0, 1, 2], [2, 3, 4])), shape=(3, 6)).tocsr()
    test = sp.coo_matrix((np.ones(6), ([0, 0, 1, 1, 2, 2], [1, 3, 0, 4, 2, 5])), shape=(3, 6)).tocsr()
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'sparse_fixture'
        folder.mkdir()
        for name, matrix in [('trnMat.pkl', train), ('valMat.pkl', dev), ('tstMat.pkl', test)]:
            with (folder / name).open('wb') as stream:
                pickle.dump(matrix, stream)
        corpus = MatrixReader(SimpleNamespace(path=temporary, dataset='fixture', sep='\t'))
        assert corpus.n_users == 4 and corpus.n_items == 7
        assert corpus.statistics['cold_evaluation_users']['test'] == 1
        assert corpus.train_clicked_set[3] == set()
        np.testing.assert_array_equal(corpus.eval_users['test'], [1, 2, 3])
        scores = torch.tensor([[0., 0., 0., 0., 0., 0., 0.],
                               [0., 9., 8., 7., 6., 5., 4.],
                               [0., 6., 9., 5., 4., 3., 2.],
                               [0., 1., 2., 6., 3., 4., 5.]])
        model = FixedScores(scores)
        dataset = SimpleNamespace(model=model, corpus=corpus, phase='test')
        dense_scores = scores[1:, 1:].clone()
        dense_scores[torch.tensor([0, 1]), torch.tensor([0, 1])] = -torch.inf
        dense_rank = dense_scores.topk(3, dim=1).indices.numpy()
        target_locations = [test.indices[test.indptr[user]:test.indptr[user + 1]].tolist()
                            for user in range(3)]
        namespace, original = original_metric_function()
        expected = {}
        for k in [2, 3]:
            namespace['args'] = SimpleNamespace(topk=k)
            recall, ndcg = original(None, dense_rank[:, :k], target_locations, np.arange(3))
            expected[f'RECALL@{k}'] = recall / 3
            expected[f'NDCG@{k}'] = ndcg / 3
        checks = []
        for user_batch in [1, 2, 8]:
            for item_chunk in [1, 2, 4, 20]:
                parser = MatrixRunner.parse_runner_args(argparse.ArgumentParser())
                args = parser.parse_args(['--eval_batch_size', str(user_batch), '--eval_item_chunk', str(item_chunk),
                                          '--early_stop', '0', '--topk', '2,3'])
                runner = MatrixRunner(args)
                actual = runner.evaluate(dataset, [2, 3], ['RECALL', 'NDCG'])
                for key in expected:
                    np.testing.assert_allclose(actual[key], expected[key], atol=1e-14, rtol=1e-14)
                assert model.training
                checks.append({'user_batch': user_batch, 'item_chunk': item_chunk, 'metrics': actual})
        # Independent hand-computed Recall@2 is (1/2 + 1/2 + 2/2) / 3.
        np.testing.assert_allclose(expected['RECALL@2'], 2 / 3, atol=1e-14)
        graph = _normalised_adjacency(corpus.n_users, corpus.n_items, corpus.train_clicked_set).to_dense().numpy()
        padded_real_nodes = list(range(1, 4)) + list(range(5, 11))
        adjacency = sp.bmat([[None, train], [train.T, None]], format='csr') + sp.eye(9)
        degree = np.asarray(adjacency.sum(1)).reshape(-1)
        scaling = sp.diags(degree ** -.5)
        expected_graph = (scaling @ adjacency @ scaling).toarray().astype(np.float32)
        np.testing.assert_array_equal(graph[padded_real_nodes][:, padded_real_nodes], expected_graph)
        return {'status': 'passed', 'source_metric': 'original Coach.calcRes',
                'synthetic_reader': corpus.statistics, 'streaming_cases': checks,
                'forward_calls': model.calls, 'graph_equivalence': 'passed',
                'ties': 'fixtures use distinct scores; equal-score ordering follows torch.topk block merges'}


def actual_data_checks():
    source = Path(__file__).resolve().parents[2] / 'SimRec' / 'Datasets'
    expected = {
        'gowalla': (25557, 19747, 294983, 21070, 105352, 22242, 106),
        'yelp': (42712, 26822, 182357, 13025, 65128, 30627, 533),
        'amazon': (76469, 83761, 966680, 69049, 345243, 70912, 81),
    }
    output = {}
    for dataset, counts in expected.items():
        corpus = MatrixReader(SimpleNamespace(path=str(source), dataset=dataset, sep='\t'))
        values = (corpus.n_users - 1, corpus.n_items - 1, corpus.train_matrix.nnz,
                  corpus.dev_matrix.nnz, corpus.test_matrix.nnz,
                  len(corpus.eval_users['test']), corpus.statistics['cold_evaluation_users']['test'])
        assert values == counts, (dataset, values, counts)
        output[dataset] = {'statistics': corpus.statistics, 'source_sha256': corpus.source_sha256}
        del corpus
        gc.collect()
    return output


def validation_resume_checks():
    """A pause between scored epochs must reuse exactly the last scored dev metrics."""
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'sparse_fixture'
        folder.mkdir()
        train = sp.coo_matrix((np.ones(2), ([0, 1], [0, 1])), shape=(3, 6)).tocsr()
        dev = sp.coo_matrix((np.ones(3), ([0, 1, 2], [2, 3, 4])), shape=(3, 6)).tocsr()
        test = sp.coo_matrix((np.ones(3), ([0, 1, 2], [1, 4, 5])), shape=(3, 6)).tocsr()
        for name, matrix in [('trnMat.pkl', train), ('valMat.pkl', dev), ('tstMat.pkl', test)]:
            with (folder / name).open('wb') as stream:
                pickle.dump(matrix, stream)
        parser = MatrixReader.parse_data_args(argparse.ArgumentParser())
        parser = MatrixRunner.parse_runner_args(parser)
        parser = MatrixSimRecTeacher.parse_model_args(parser)
        args = parser.parse_args(['--path', temporary, '--dataset', 'fixture', '--epoch', '5',
                                 '--validation_every', '3', '--early_stop', '0', '--buffer', '0',
                                 '--emb_size', '4', '--n_layers', '2', '--topk', '2,3',
                                 '--main_metric', 'NDCG@2', '--batch_size', '2', '--num_workers', '0',
                                 '--model_path', str(Path(temporary) / 'resume' / 'best.pt')])
        args.device = torch.device('cpu')
        corpus = MatrixReader(args)

        def data_for(model):
            output = {phase: model.Dataset(model, corpus, phase) for phase in ['train', 'dev', 'test']}
            for dataset in output.values():
                dataset.prepare()
            return output

        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)
        model = MatrixSimRecTeacher(args, corpus)
        runner = MatrixRunner(args)
        checkpoint_json = Path(args.model_path).with_suffix('.last.json')

        def stop_after_second_epoch():
            if not checkpoint_json.exists():
                return False
            history = json.loads(checkpoint_json.read_text(encoding='utf-8'))
            return history[-1]['epoch'] >= 2

        runner.pause_requested = stop_after_second_epoch
        with patch('torch.cuda.is_available', return_value=False):
            try:
                runner.train(data_for(model))
                raise AssertionError('Expected a safe pause after epoch two.')
            except SystemExit as stopped:
                assert stopped.code == 75
            args.resume = 1
            restored = MatrixSimRecTeacher(args, corpus)
            resumed = MatrixRunner(args)
            resumed.train(data_for(restored))
        history = json.loads(checkpoint_json.read_text(encoding='utf-8'))
        metadata = json.loads(Path(args.model_path).with_suffix('.validation.json').read_text(encoding='utf-8'))
        epochs = [record['epoch'] for record in metadata['evaluations']]
        assert epochs == [1, 4, 5], epochs
        assert history[0]['dev'] == history[1]['dev'] == history[2]['dev']
        assert resumed.best_epoch in epochs
        calls = {'count': 0}
        original = resumed._evaluate_full

        def observe(dataset, topks, metrics):
            calls['count'] += 1
            return original(dataset, topks, metrics)

        resumed._evaluate_full = observe
        resumed.evaluate(data_for(restored)['dev'], [2], ['RECALL', 'NDCG'])
        assert calls['count'] == 1 and not resumed.last_evaluation_reused
        assert getattr(restored, '_evaluation_embeddings', None) is None
        return {'status': 'passed', 'paused_after_epoch': 2, 'resumed_from_epoch': 3,
                'actually_scored_epochs': epochs, 'cached_rows': [2, 3],
                'final_standalone_validation': 'fresh', 'best_epoch': resumed.best_epoch}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--actual-data', action='store_true')
    args = parser.parse_args()
    result = synthetic_checks()
    result['validation_resume'] = validation_resume_checks()
    if args.actual_data:
        result['actual_data'] = actual_data_checks()
    destination = Path(__file__).resolve().parents[1] / 'reports' / 'matrix_integration_verification.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
