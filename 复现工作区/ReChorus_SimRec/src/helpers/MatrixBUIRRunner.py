"""Use MatrixRunner scheduling/evaluation and the native BUIR target update.

MatrixRunner.fit records the epoch then delegates through this MRO to
BUIRRunner.fit. Checkpointing and safe pause logic remain inherited.
"""
from helpers.MatrixRunner import MatrixRunner
from helpers.BUIRRunner import BUIRRunner


class MatrixBUIRRunner(MatrixRunner, BUIRRunner):
    pass
