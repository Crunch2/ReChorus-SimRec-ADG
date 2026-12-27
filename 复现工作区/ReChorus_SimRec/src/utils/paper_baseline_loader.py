"""Load existing verified model definitions with a private argument namespace.

Only algorithm modules are loaded. The original training CLI and its Params
module are never imported. Each model receives its own namespace and globals.
"""

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace

from utils.simrec_losses import row_logsumexp


EXPERIMENT_ROOT = Path(__file__).resolve().parents[4] / '复现实验'


def load_definitions(filename, overrides=None, removed_imports=()):
    source = EXPERIMENT_ROOT / filename
    tree = ast.parse(source.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.module in removed_imports)]
    module = ModuleType('_rechorus_paper_' + source.stem)
    module.__file__ = str(source)
    module.__dict__.update(overrides or {})
    exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), module.__dict__)
    return module


def create_runtime(configuration, user_count, item_count):
    arguments = SimpleNamespace(**configuration)
    arguments.user, arguments.item = user_count, item_count
    arguments.latdim = configuration['latdim']
    arguments.candidate_chunk = configuration['candidate_chunk']
    routing = load_definitions('routing_numerics.py')
    modules = {
        'additional_baselines': load_definitions('additional_baselines.py'),
        'graph_baselines': load_definitions('graph_baselines.py'),
        'autoencoder_baselines': load_definitions('autoencoder_baselines.py'),
        'disentangled_baseline': load_definitions('disentangled_baseline.py',
                                                 {'weighted_spmm': routing.weighted_spmm},
                                                 ('routing_numerics',)),
        'stacked_baseline': load_definitions('stacked_baseline.py'),
        'walk_baseline': load_definitions('walk_baseline.py'),
        'baseline_numerics': load_definitions('baseline_numerics.py'),
    }
    namespace = {'args': arguments, 'row_logsumexp': row_logsumexp}
    exports = {
        'additional_baselines': ['BiasMF', 'NeuMF', 'FixedGraphDataset'],
        'graph_baselines': ['NGCF', 'LRGCCF'],
        'autoencoder_baselines': ['UserAutoRec', 'GCMC'],
        'disentangled_baseline': ['DGCF'],
        'stacked_baseline': ['STAR_GCN'],
        'walk_baseline': ['PinSageID'],
        'baseline_numerics': ['hccf_losses', 'ncl_prototype'],
    }
    for name, names in exports.items():
        namespace.update({key: getattr(modules[name], key) for key in names})
    return load_definitions('baseline_models.py', namespace,
                            ('Params', 'StableOps', *modules.keys()))
