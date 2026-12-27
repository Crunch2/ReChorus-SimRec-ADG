# -*- coding: UTF-8 -*-
"""Matrix evaluation adapter for SimRecADG on sparse-matrix splits."""

from helpers.MatrixReader import MatrixEvaluationDataset
from models.general.MatrixSimRec import MatrixSimRec
from models.general.SimRecADG import SimRecADG


class MatrixSimRecADG(MatrixSimRec, SimRecADG):
    """Combines MatrixReader/MatrixRunner evaluation caching with SimRecADG."""

    reader, runner = 'MatrixReader', 'MatrixRunner'

    def begin_evaluation(self):
        _, _, users, items = self._encode_student()
        self._evaluation_embeddings = (users, items)

    class Dataset(MatrixEvaluationDataset, SimRecADG.Dataset):
        pass
