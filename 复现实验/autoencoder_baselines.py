"""Author-architecture AutoRec and GCMC with the implicit-ranking BPR adapter."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def sparse_interactions(matrix,device):
    values=matrix.tocoo()
    return torch.sparse_coo_tensor(torch.as_tensor(np.vstack([values.row,values.col]),dtype=torch.long),
        torch.as_tensor(values.data,dtype=torch.float32),values.shape,device=device).coalesce()


class UserAutoRec(nn.Module):
    """U-AutoRec: sigmoid encoder, linear decoder, full-weight L2/2.

    Sparse multiplication computes R @ V without a dense user-item batch.
    The output bias is folded into an extra constant coordinate for evaluation.
    """
    def __init__(self,matrix,dimension,device):
        super().__init__()
        self.register_buffer('interaction',sparse_interactions(matrix,device))
        self.encoder=nn.Linear(matrix.shape[1],dimension)
        self.decoder=nn.Linear(dimension,matrix.shape[1])
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.zeros_(self.decoder.bias)

    def user_features(self):
        return torch.sigmoid(torch.sparse.mm(self.interaction,self.encoder.weight.T)+self.encoder.bias)

    def encode(self):
        users=self.user_features()
        return (torch.cat([users,torch.ones_like(users[:,:1])],1),
                torch.cat([self.decoder.weight,self.decoder.bias[:,None]],1))

    def loss(self,users,positives,negatives,regularization):
        features=self.user_features()[users]
        positive=(features*self.decoder.weight[positives]).sum(-1)+self.decoder.bias[positives]
        negative=(features*self.decoder.weight[negatives]).sum(-1)+self.decoder.bias[negatives]
        main=-F.logsigmoid(positive-negative).mean()
        penalty=.5*regularization*(self.encoder.weight.square().sum()+self.decoder.weight.square().sum())
        return main+penalty,{'mainLoss':main,'regLoss':penalty}


class GCMC(nn.Module):
    """One positive support, one-hot IDs, shared GCN/dense and full bilinear bases.

    The author's decoder already returns logits (activation identity in model.py).
    BPR trains those scores for the present implicit-feedback datasets.
    """
    def __init__(self,users,items,dimension,graph,dropout,bases=2):
        super().__init__()
        self.n_users,self.n_items=users,items
        self.dropout=dropout
        self.register_buffer('graph',graph)
        # Folding block-identity features into their shared projection avoids
        # materializing an (n_users+n_items)-square identity matrix.
        self.node_features=nn.Embedding(users+items,dimension)
        self.dense=nn.Parameter(torch.empty(dimension,dimension))
        self.bases=nn.ParameterList(nn.Parameter(torch.empty(dimension,dimension)) for _ in range(bases))
        self.coefficients=nn.Parameter(torch.empty(bases,1))
        for value in [self.node_features.weight,self.dense,*self.bases,self.coefficients]:
            nn.init.xavier_uniform_(value)

    def latent(self):
        raw_users=self.node_features.weight[:self.n_users]
        raw_items=self.node_features.weight[self.n_users:]
        if self.training and self.dropout:
            # Sparse dropout on block identity features drops one scalar per
            # node; every latent coordinate of that node shares its mask.
            user_mask=F.dropout(torch.ones(self.n_users,device=raw_users.device,dtype=raw_users.dtype),self.dropout,True)
            item_mask=F.dropout(torch.ones(self.n_items,device=raw_items.device,dtype=raw_items.dtype),self.dropout,True)
            raw_users=raw_users*user_mask[:,None]
            raw_items=raw_items*item_mask[:,None]
        hidden=F.relu(torch.sparse.mm(self.graph,torch.cat([raw_users,raw_items],0)))
        users=F.dropout(hidden[:self.n_users],self.dropout,self.training)@self.dense
        items=F.dropout(hidden[self.n_users:],self.dropout,self.training)@self.dense
        return users,items

    def encode(self):
        users,items=self.latent()
        relation=sum(value*self.coefficients[index,0] for index,value in enumerate(self.bases))
        return users@relation,items

    def loss(self,users,positives,negatives,regularization):
        all_users,all_items=self.encode()
        gap=(all_users[users]*(all_items[positives]-all_items[negatives])).sum(-1)
        main=-F.logsigmoid(gap).mean()
        # The author's CE objective has no explicit L2. The starting config uses
        # zero; this optional term is recorded when shared L2 tuning is requested.
        penalty=.5*regularization*sum(value.square().sum() for value in self.parameters())
        return main+penalty,{'mainLoss':main,'regLoss':penalty}
