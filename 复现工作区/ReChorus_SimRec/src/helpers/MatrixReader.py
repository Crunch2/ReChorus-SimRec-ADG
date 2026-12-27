"""Read the author-provided SimRec matrix splits through ReChorus.

Matrices retain their original zero-based coordinates and exact shapes.
ReChorus DataFrames and clicked sets add one to each ID, reserving zero.
"""

import hashlib
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from helpers.BaseReader import BaseReader


class MatrixReader(BaseReader):
    @staticmethod
    def parse_data_args(parser):
        parser = BaseReader.parse_data_args(parser)
        parser.set_defaults(path='../../SimRec/Datasets', dataset='gowalla')
        return parser

    def __init__(self, args):
        super().__init__(args)
        # Preserve every row in the published matrices, including cold users.
        for user in range(1, self.n_users):
            self.train_clicked_set.setdefault(user, set())
            self.residual_clicked_set.setdefault(user, set())

    def _read_data(self):
        prefix = Path(self.prefix).resolve()
        dataset = self.dataset.removeprefix('sparse_')
        folders = [prefix / self.dataset, prefix / ('sparse_' + dataset), prefix]
        self.source_dir = next((folder for folder in folders if (folder / 'trnMat.pkl').is_file()), None)
        if self.source_dir is None:
            raise FileNotFoundError('No published matrix splits found under ' + str(prefix))
        filenames = {'train': 'trnMat.pkl', 'dev': 'valMat.pkl', 'test': 'tstMat.pkl'}
        self.source_files = {phase: self.source_dir / filename for phase, filename in filenames.items()}
        self.source_sha256 = {phase: hashlib.sha256(path.read_bytes()).hexdigest()
                              for phase, path in self.source_files.items()}
        self.cache_path = self.source_dir / 'MatrixReader.pkl'
        self.matrices = {}
        self.data_df = {}
        for phase, path in self.source_files.items():
            with path.open('rb') as stream:
                values = pickle.load(stream)
            matrix = sp.csr_matrix(values != 0, dtype=np.float32)
            matrix.sum_duplicates()
            matrix.data.fill(1.)
            matrix.eliminate_zeros()
            matrix.sort_indices()
            self.matrices[phase] = matrix
            entries = matrix.tocoo()
            frame = pd.DataFrame({'user_id': entries.row.astype(np.int64) + 1,
                                  'item_id': entries.col.astype(np.int64) + 1,
                                  'time': np.zeros(matrix.nnz, dtype=np.int64)})
            if phase != 'train':
                # Evaluation is handled per user by MatrixRunner, without sampled negatives.
                frame['neg_items'] = [np.empty(0, dtype=np.int64)] * len(frame)
            self.data_df[phase] = frame
        self.matrix_shape = self.matrices['train'].shape
        if any(matrix.shape != self.matrix_shape for matrix in self.matrices.values()):
            raise ValueError('Training, validation and test matrices must have identical shapes.')
        self.overlap_counts = {}
        for left, right in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
            overlap = self.matrices[left].multiply(self.matrices[right]).nnz
            self.overlap_counts[left + '_' + right] = overlap
            if overlap:
                raise ValueError('Published matrix splits overlap: ' + left + '/' + right)
        self.n_users, self.n_items = self.matrix_shape[0] + 1, self.matrix_shape[1] + 1
        self.train_matrix = self.matrices['train']
        self.dev_matrix = self.matrices['dev']
        self.test_matrix = self.matrices['test']
        self.eval_users = {phase: np.flatnonzero(np.diff(self.matrices[phase].indptr)) + 1
                           for phase in ['dev', 'test']}
        self.all_df = pd.concat([frame[['user_id', 'item_id', 'time']]
                                 for frame in self.data_df.values()], ignore_index=True)
        training_degree = np.diff(self.train_matrix.indptr)
        self.statistics = {'users': self.matrix_shape[0], 'items': self.matrix_shape[1],
                           'interactions': {phase: int(matrix.nnz) for phase, matrix in self.matrices.items()},
                           'evaluation_users': {phase: len(users) for phase, users in self.eval_users.items()},
                           'cold_evaluation_users': {
                               phase: int((training_degree[users - 1] == 0).sum())
                               for phase, users in self.eval_users.items()},
                           'overlap_counts': self.overlap_counts,
                           'id_offset': 1, 'evaluation_mask': 'train_only',
                           'time_field': 'constant_zero_for_ID_only_models'}
        logging.info('MatrixReader %s statistics: %s', dataset, self.statistics)


class MatrixEvaluationDataset:
    """Keep evaluation per-user in MatrixRunner instead of buffering item lists."""

    def prepare(self):
        if self.phase == 'train':
            return super().prepare()
