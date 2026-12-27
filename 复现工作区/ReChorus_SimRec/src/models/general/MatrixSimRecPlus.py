# -*- coding: UTF-8 -*-
"""Matrix evaluation adapter for SimRecPlus on sparse-matrix splits."""

from helpers.MatrixReader import MatrixEvaluationDataset
from models.general.MatrixSimRec import MatrixSimRec
from models.general.SimRecPlus import SimRecPlus


class MatrixSimRecPlus(MatrixSimRec, SimRecPlus):
    """Combines MatrixReader/MatrixRunner evaluation caching with SimRecPlus objectives."""

    reader, runner = 'MatrixReader', 'MatrixRunner'

    class Dataset(MatrixEvaluationDataset, SimRecPlus.Dataset):
        pass
