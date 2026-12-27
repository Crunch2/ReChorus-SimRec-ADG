"""Verified paper algorithms exposed as a native ReChorus GeneralModel.

The paper cores retain their zero-based IDs internally. The ReChorus Dataset
and evaluation interfaces use IDs starting at one and map them at this boundary.
"""

from types import SimpleNamespace

import numpy as np
import torch

from models.BaseModel import GeneralModel
from helpers.MatrixReader import MatrixEvaluationDataset
from utils.paper_baseline_loader import create_runtime


class PaperBaseline(GeneralModel):
    reader, runner = 'MatrixReader', 'PaperBaselineRunner'
    extra_log_args = ['paper_model', 'emb_size', 'baseline_layers']
    supported_models = ['biasmf', 'neumf', 'lightgcn', 'ngcf', 'gccf', 'autorec', 'gcmc',
                        'sgl', 'hccf', 'ncl', 'dgcf', 'stgcn', 'slrec', 'pinsage']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--paper_model', choices=PaperBaseline.supported_models, required=True)
        parser.add_argument('--emb_size', type=int, default=32)
        parser.add_argument('--baseline_layers', type=int, default=2)
        parser.add_argument('--baseline_ssl', type=float, default=.1)
        parser.add_argument('--baseline_temp', type=float, default=.2)
        parser.add_argument('--baseline_proto', type=float, default=1e-6)
        parser.add_argument('--baseline_clusters', type=int, default=1000)
        parser.add_argument('--baseline_cluster_every', type=int, default=3)
        parser.add_argument('--baseline_dropout', type=float, default=.1)
        parser.add_argument('--candidate_chunk', type=int, default=8192)
        parser.add_argument('--reg', type=float, default=1e-4)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.l2 != 0:
            raise ValueError('PaperBaseline uses --reg in the source loss. Set optimizer --l2 0.')
        self.paper_model = args.paper_model
        self.configuration = {
            'baseline': args.paper_model, 'baseline_layers': args.baseline_layers,
            'latdim': args.emb_size, 'batch': args.batch_size, 'seed': args.random_seed,
            'baseline_ssl': args.baseline_ssl, 'baseline_temp': args.baseline_temp,
            'baseline_proto': args.baseline_proto, 'baseline_clusters': args.baseline_clusters,
            'baseline_cluster_every': args.baseline_cluster_every,
            'baseline_dropout': args.baseline_dropout, 'reg': args.reg,
            'candidate_chunk': args.candidate_chunk, 'device': str(args.device),
        }
        matrix = corpus.train_matrix
        runtime = create_runtime(self.configuration, matrix.shape[0], matrix.shape[1])
        handler = SimpleNamespace(trnfile='in_memory_training_matrix', loadOneFile=lambda path: matrix)
        self.algorithm = runtime.BaselineWrapper(self.configuration, handler)
        self._evaluation_embeddings = None

    @property
    def canonical_name(self):
        return {'biasmf': 'BiasMF', 'neumf': 'NeuMF', 'lightgcn': 'LightGCN',
                'ngcf': 'NGCF', 'gccf': 'GCCF', 'autorec': 'AutoRec', 'gcmc': 'GCMC',
                'sgl': 'SGL', 'hccf': 'HCCF', 'ncl': 'NCL', 'dgcf': 'DGCF',
                'stgcn': 'STAR-GCN', 'slrec': 'SLRec', 'pinsage': 'PinSage'}[self.paper_model]

    def customize_parameters(self):
        # Source losses define model-specific L2 terms, including bias rules.
        return [{'params': [value for value in self.parameters() if value.requires_grad],
                 'weight_decay': 0.}]

    def begin_evaluation(self):
        self._evaluation_embeddings = None
        if self.paper_model != 'neumf':
            with torch.no_grad():
                self._evaluation_embeddings = self.algorithm.encode()

    def end_evaluation(self):
        self._evaluation_embeddings = None

    def forward(self, feed_dict):
        users, items = feed_dict['user_id'].long() - 1, feed_dict['item_id'].long() - 1
        if self.paper_model == 'neumf':
            prediction = self.algorithm.core(users[:, None].expand_as(items), items)
        else:
            encoded = self._evaluation_embeddings if self._evaluation_embeddings is not None else self.algorithm.encode()
            if feed_dict.get('shared_candidates', False):
                prediction = encoded[0][users] @ encoded[1][items[0]].T
            else:
                prediction = (encoded[0][users][:, None] * encoded[1][items]).sum(-1)
        return {'prediction': prediction}

    def training_loss(self, feed_dict):
        users = feed_dict['user_id'].long() - 1
        positives = feed_dict['positive_item'].long() - 1
        negatives = feed_dict['negative_item'].long() - 1
        loss, terms = self.algorithm.training_loss(users, positives, negatives)
        self.last_losses = {key: float(value.detach()) for key, value in terms.items()}
        return loss

    def loss(self, out_dict):
        return self.training_loss(out_dict)

    def get_extra_state(self):
        # NCL prototypes are attributes of the original class, not parameters or
        # buffers. Persist them so a resumed epoch reuses the same cluster step.
        state = {}
        if self.paper_model == 'ncl':
            names = ['user_centroids', 'item_centroids', 'user_2cluster', 'item_2cluster']
            state.update({key: getattr(self.algorithm.core, key, None) for key in names})
        if self.paper_model in ('stgcn', 'pinsage'):
            # BaseRunner preserves the global RNGs. These source algorithms also
            # own a RandomState, which controls masks/neighborhood resampling.
            # Use tensors/primitives so best.pt remains weights_only compatible.
            algorithm, keys, position, has_gauss, cached_gaussian = self.algorithm.core.rng.get_state()
            state['private_numpy_rng'] = {
                'algorithm': algorithm,
                'keys': torch.as_tensor(keys.astype(np.int64)),
                'position': position,
                'has_gauss': has_gauss,
                'cached_gaussian': cached_gaussian,
            }
        return state

    def set_extra_state(self, state):
        if self.paper_model == 'ncl':
            for key, value in state.items():
                setattr(self.algorithm.core, key, value.to(self.device) if value is not None else None)
        if self.paper_model in ('stgcn', 'pinsage'):
            rng = state['private_numpy_rng']
            self.algorithm.core.rng.set_state((
                rng['algorithm'], rng['keys'].detach().cpu().numpy().astype(np.uint32),
                rng['position'], rng['has_gauss'], rng['cached_gaussian']))

    class Dataset(MatrixEvaluationDataset, GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)
            feed['positive_item'] = int(self.data['item_id'][index])
            if self.phase == 'train':
                feed['negative_item'] = int(self.data['neg_items'][index][0])
            return feed
