"""Author-computation NGCF and LR-GCCF adapters; provenance is stored separately."""
import torch
from torch import nn
import torch.nn.functional as F


class NGCF(nn.Module):
    """Port of the original TensorFlow _create_ngcf_embed/create_bpr_loss.

    The normalized copy is appended for prediction, while the unnormalized
    hidden state feeds the next layer, exactly as in the author's code.
    """
    def __init__(self, users, items, dimension, layers, graph, dropout, batch_size):
        super().__init__()
        self.user_embedding = nn.Embedding(users,dimension)
        self.item_embedding = nn.Embedding(items,dimension)
        self.register_buffer('graph',graph)
        self.layers, self.dropout, self.batch_size = layers, dropout, batch_size
        self.weights = nn.ParameterDict()
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        for index in range(layers):
            for prefix,shape in [('W_gc',(dimension,dimension)),('b_gc',(1,dimension)),
                                 ('W_bi',(dimension,dimension)),('b_bi',(1,dimension))]:
                parameter = nn.Parameter(torch.empty(shape))
                nn.init.xavier_uniform_(parameter)
                self.weights[f'{prefix}_{index}'] = parameter

    def encode(self):
        hidden = torch.cat([self.user_embedding.weight,self.item_embedding.weight],0)
        outputs = [hidden]
        for index in range(self.layers):
            neighbors = torch.sparse.mm(self.graph,hidden)
            aggregate = F.leaky_relu(neighbors@self.weights[f'W_gc_{index}']+self.weights[f'b_gc_{index}'],.2)
            interaction = F.leaky_relu((hidden*neighbors)@self.weights[f'W_bi_{index}']+self.weights[f'b_bi_{index}'],.2)
            hidden = F.dropout(aggregate+interaction,p=self.dropout,training=self.training)
            # TensorFlow l2_normalize clamps squared norm before taking sqrt.
            normalized = hidden*hidden.square().sum(1,keepdim=True).clamp_min(1e-12).rsqrt()
            outputs.append(normalized)
        combined = torch.cat(outputs,1)
        return combined[:self.user_embedding.num_embeddings],combined[self.user_embedding.num_embeddings:]

    def loss(self,users,positives,negatives,regularization):
        all_users,all_items = self.encode()
        anchor,positive,negative = all_users[users],all_items[positives],all_items[negatives]
        gap = (anchor*(positive-negative)).sum(-1)
        main = -F.logsigmoid(gap).mean()
        # Original source regularizes the propagated batch representations and
        # divides by configured batch_size, including the final partial batch.
        penalty = regularization*(anchor.square().sum()+positive.square().sum()+negative.square().sum())/(2*self.batch_size)
        return main+penalty,{'mainLoss':main,'regLoss':penalty}


class LRGCCF(nn.Module):
    """Original linear propagation, layer concatenation and encoded-row L2."""
    def __init__(self,users,items,dimension,layers,graph):
        super().__init__()
        self.user_embedding = nn.Embedding(users,dimension)
        self.item_embedding = nn.Embedding(items,dimension)
        self.register_buffer('graph',graph)
        self.layers = layers
        # SimRec A.2 prescribes Xavier; the author standalone scripts use normal.
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def encode(self):
        hidden = torch.cat([self.user_embedding.weight,self.item_embedding.weight],0)
        outputs = [hidden]
        for _ in range(self.layers):
            hidden = torch.sparse.mm(self.graph,hidden)
            outputs.append(hidden)
        combined = torch.cat(outputs,1)
        return combined[:self.user_embedding.num_embeddings],combined[self.user_embedding.num_embeddings:]

    def loss(self,users,positives,negatives,regularization):
        all_users,all_items = self.encode()
        anchor,positive,negative = all_users[users],all_items[positives],all_items[negatives]
        gap = (anchor*(positive-negative)).sum(-1)
        main = -F.logsigmoid(gap).mean()
        penalty = regularization*(anchor.square()+positive.square()+negative.square()).sum(1).mean()
        return main+penalty,{'mainLoss':main,'regLoss':penalty}
