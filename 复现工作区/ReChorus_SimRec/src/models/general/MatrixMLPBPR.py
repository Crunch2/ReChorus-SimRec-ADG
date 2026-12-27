"""Same residual SimRec student trained with BPR and full embedding L2."""

import torch.nn as nn
import torch.nn.functional as F

from helpers.MatrixReader import MatrixEvaluationDataset
from models.BaseModel import GeneralModel
from models.general.SimRec import ResidualMLP


class MatrixMLPBPR(GeneralModel):
    reader, runner = 'MatrixReader', 'MatrixRunner'
    canonical_name = 'MLP-BPR'
    extra_log_args = ['emb_size', 'mlp_layers']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=32)
        parser.add_argument('--mlp_layers', type=int, default=1)
        parser.add_argument('--reg', type=float, default=1e-7)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.l2 != 0:
            raise ValueError('MLP-BPR uses --reg in the objective. Set optimizer --l2 0.')
        self.reg = args.reg
        self.user_embedding = nn.Embedding(self.user_num, args.emb_size)
        self.item_embedding = nn.Embedding(self.item_num, args.emb_size)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        self.mlp = ResidualMLP(args.emb_size, args.mlp_layers)
        self._evaluation_embeddings = None

    def begin_evaluation(self):
        self._evaluation_embeddings = (self.mlp(self.user_embedding.weight),
                                       self.mlp(self.item_embedding.weight))

    def end_evaluation(self):
        self._evaluation_embeddings = None

    def forward(self, feed_dict):
        encoded = self._evaluation_embeddings
        if encoded is None:
            encoded = self.mlp(self.user_embedding.weight), self.mlp(self.item_embedding.weight)
        users, items = encoded
        user_ids, item_ids = feed_dict['user_id'], feed_dict['item_id']
        if feed_dict.get('shared_candidates', False):
            scores = users[user_ids] @ items[item_ids[0]].T
        else:
            scores = (users[user_ids][:, None] * items[item_ids]).sum(-1)
        return {'prediction': scores}

    def loss(self, out_dict):
        scores = out_dict['prediction']
        main = F.softplus(-(scores[:, :1] - scores[:, 1:])).mean()
        regularizer = self.reg * (self.user_embedding.weight[1:].square().sum()
                                  + self.item_embedding.weight[1:].square().sum())
        return main + regularizer

    class Dataset(MatrixEvaluationDataset, GeneralModel.Dataset):
        pass
