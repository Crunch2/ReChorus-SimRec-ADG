"""Paper-formula BiasMF and a PyTorch port of the author's Keras NeuMF network.

Source equations and implementation differences are recorded in 补充基线接入记录.md.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class FixedGraphDataset:
    """The two counts and graph required by the original LightGCN class."""
    def __init__(self, matrix, graph):
        self.n_users, self.m_items = matrix.shape
        self.graph = graph

    def getSparseGraph(self):
        return self.graph


class BiasMF(nn.Module):
    def __init__(self, users, items, dimension):
        super().__init__()
        self.user_embedding = nn.Embedding(users, dimension)
        self.item_embedding = nn.Embedding(items, dimension)
        self.user_bias = nn.Embedding(users, 1)
        self.item_bias = nn.Embedding(items, 1)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, users, items):
        return ((self.user_embedding(users) * self.item_embedding(items)).sum(-1)
                + self.user_bias(users).squeeze(-1) + self.item_bias(items).squeeze(-1))

    def encode(self):
        # Dot product of these augmented rows equals p_u*q_i + b_u + b_i.
        user, item = self.user_embedding.weight, self.item_embedding.weight
        return (torch.cat([user, self.user_bias.weight, torch.ones_like(self.user_bias.weight)], 1),
                torch.cat([item, torch.ones_like(self.item_bias.weight), self.item_bias.weight], 1))

    def loss(self, users, positives, negatives, regularization):
        main = F.softplus(self(users, negatives) - self(users, positives)).mean()
        rows = [self.user_embedding(users), self.item_embedding(positives), self.item_embedding(negatives),
                self.user_bias(users), self.item_bias(positives), self.item_bias(negatives)]
        penalty = regularization * sum(row.square().sum() for row in rows) / (2 * len(users))
        return main + penalty, {'mainLoss': main, 'regLoss': penalty}


class NeuMF(nn.Module):
    """Author get_model: separate GMF/MLP tables, ReLU tower, learned fusion.

    As specified in SimRec A.2, use Xavier and dimension 32 (per branch).
    Scores are pre-sigmoid logits. BCEWithLogits gives the same CE objective.
    """
    negative_count = 4

    def __init__(self, users, items, dimension):
        super().__init__()
        self.user_embedding = nn.Embedding(users, dimension)
        self.item_embedding = nn.Embedding(items, dimension)
        self.mlp_user_embedding = nn.Embedding(users, dimension)
        self.mlp_item_embedding = nn.Embedding(items, dimension)
        widths = [2 * dimension, dimension, max(1, dimension // 2), max(1, dimension // 4)]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        self.prediction = nn.Linear(dimension + widths[-1], 1)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

    def forward(self, users, items):
        gmf = self.user_embedding(users) * self.item_embedding(items)
        mlp = torch.cat([self.mlp_user_embedding(users), self.mlp_item_embedding(items)], -1)
        for layer in self.layers:
            mlp = F.relu(layer(mlp))
        return self.prediction(torch.cat([gmf, mlp], -1)).squeeze(-1)

    def score_all_items(self, users, chunk=512):
        """Exact all-item logits, with the first dense layer split by its inputs.

        This computes the same nonlinear network for every pair; the broadcast
        and item chunks avoid materializing an entire user-item-feature cube.
        """
        d = self.user_embedding.embedding_dim
        first = self.layers[0]
        left = F.linear(self.mlp_user_embedding(users), first.weight[:, :d], first.bias)
        weighted_users = self.user_embedding(users) * self.prediction.weight[0, :d]
        result = []
        for begin in range(0, self.item_embedding.num_embeddings, chunk):
            end = begin + chunk
            right = F.linear(self.mlp_item_embedding.weight[begin:end], first.weight[:, d:])
            hidden = F.relu(left[:, None, :] + right[None, :, :])
            for layer in self.layers[1:]:
                hidden = F.relu(layer(hidden))
            mlp_score = F.linear(hidden, self.prediction.weight[:, d:], self.prediction.bias).squeeze(-1)
            gmf_score = weighted_users @ self.item_embedding.weight[begin:end].T
            result.append(gmf_score + mlp_score)
        return torch.cat(result, dim=1)

    def loss(self, users, positives, negatives, matrix, regularization):
        # Keep the provided valid negative, and sample the other three against
        # training interactions only, as in the author's get_train_instances.
        user_ids = users.detach().cpu().numpy()
        sampled = np.random.randint(matrix.shape[1], size=(len(users), self.negative_count - 1))
        repeated = np.repeat(user_ids, sampled.shape[1])
        flat = sampled.reshape(-1)
        occupied = np.asarray(matrix[repeated, flat]).reshape(-1) != 0
        while occupied.any():
            flat[occupied] = np.random.randint(matrix.shape[1], size=int(occupied.sum()))
            occupied = np.asarray(matrix[repeated, flat]).reshape(-1) != 0
        additional = torch.as_tensor(sampled, dtype=torch.long, device=users.device)
        all_negatives = torch.cat([negatives[:, None], additional], dim=1).reshape(-1)
        positive_score = self(users, positives)
        negative_score = self(users.repeat_interleave(self.negative_count), all_negatives)
        main = (F.softplus(-positive_score).sum() + F.softplus(negative_score).sum()) / (len(users) * (1 + self.negative_count))
        # Original Keras l2 regularizers act on complete embedding/dense weights.
        regularized = [self.user_embedding, self.item_embedding, self.mlp_user_embedding,
                       self.mlp_item_embedding, *self.layers]
        penalty = regularization * sum(layer.weight.square().sum() for layer in regularized)
        return main + penalty, {'mainLoss': main, 'regLoss': penalty}
