"""PinSage weighted-convolution ID adaptation; provenance is recorded separately."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def visit_graph(matrix,rng,walks=10,traversals=2,termination=.5,neighbors=3):
    """Uniform two-hop bipartite walks, then the DGL CPU top-count rule.

    Rows are target nodes and columns are visited same-type source nodes.
    Termination is tested before the second and subsequent complete traversals.
    A self-visit is retained, exactly like the referenced DGL selector.
    """
    forward,backward=matrix.tocsr(),matrix.T.tocsr()
    size=forward.shape[0]
    current=np.repeat(np.arange(size),walks)
    target=current.copy()
    rows,columns=[],[]
    def hop(ids,graph):
        valid=ids>=0
        degree=np.diff(graph.indptr)[ids.clip(min=0)]
        valid &= degree>0
        selected=graph.indptr[ids.clip(min=0)]+(rng.random_sample(ids.size)*degree).astype(np.int64)
        result=np.full(ids.shape,-1,dtype=np.int64)
        result[valid]=graph.indices[selected[valid]]
        return result
    for iteration in range(traversals):
        if iteration:current[rng.random_sample(current.size)<termination]=-1
        current=hop(hop(current,forward),backward)
        valid=current>=0
        rows.append(target[valid]);columns.append(current[valid])
    rows,columns=np.concatenate(rows),np.concatenate(columns)
    if rows.size==0:return np.empty((2,0),dtype=np.int64),np.empty(0,dtype=np.float32)
    codes,counts=np.unique(rows.astype(np.int64)*size+columns,return_counts=True)
    rows,columns=codes//size,codes%size
    order=np.lexsort((-columns,-counts,rows))
    rows,columns,counts=rows[order],columns[order],counts[order]
    positions=np.arange(len(rows))
    starts=np.maximum.accumulate(np.where(np.r_[True,rows[1:]!=rows[:-1]],positions,0))
    keep=positions-starts<neighbors
    return np.stack([rows[keep],columns[keep]]),counts[keep].astype(np.float32)


class WeightedLayer(nn.Module):
    def __init__(self,dimension,dropout):
        super().__init__()
        self.Q=nn.Linear(dimension,dimension)
        self.W=nn.Linear(2*dimension,dimension)
        self.dropout=dropout
        for layer in [self.Q,self.W]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,hidden,graph):
        messages=F.relu(self.Q(F.dropout(hidden,self.dropout,self.training)))
        neighbors=torch.sparse.mm(graph,messages)
        denominator=torch.sparse.sum(graph,dim=1).to_dense().clamp_min(1)[:,None]
        combined=torch.cat([neighbors/denominator,hidden],1)
        output=F.relu(self.W(F.dropout(combined,self.dropout,self.training)))
        norm=output.norm(2,1,keepdim=True)
        return output/torch.where(norm==0,torch.ones_like(norm),norm)


class PinSageID(nn.Module):
    def __init__(self,matrix,dimension,layers,dropout,seed,device):
        super().__init__()
        self.n_users,self.n_items=matrix.shape
        self.user_embedding=nn.Embedding(self.n_users,dimension)
        self.item_embedding=nn.Embedding(self.n_items,dimension)
        self.user_bias=nn.Parameter(torch.zeros(self.n_users,1))
        self.item_bias=nn.Parameter(torch.zeros(self.n_items,1))
        self.convolutions=nn.ModuleList(WeightedLayer(dimension,dropout) for _ in range(layers))
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        self.walks,self.traversals,self.termination,self.neighbors=10,2,.5,3
        self.matrix=matrix.tocsr()
        self.rng=np.random.RandomState(seed)
        self.margin=1.
        self.graph_names={}
        # A separately seeded fixed evaluation neighborhood keeps repeated
        # validation and final-test scoring deterministic and train-only.
        evaluation_rng=np.random.RandomState(seed+1000003)
        for mode in ['evaluation','training']:
            for role,adjacency in [('user',self.matrix),('item',self.matrix.T.tocsr())]:
                names=[]
                for index in range(layers):
                    indices,weights=visit_graph(adjacency,evaluation_rng if mode=='evaluation' else self.rng)
                    name=f'{mode}_{role}_{index}'
                    graph=torch.sparse_coo_tensor(torch.as_tensor(indices,dtype=torch.long),
                        torch.as_tensor(weights),(adjacency.shape[0],adjacency.shape[0]),device=device).coalesce()
                    self.register_buffer(name,graph)
                    names.append(name)
                self.graph_names[mode,role]=names

    def start_epoch(self):
        for role,adjacency in [('user',self.matrix),('item',self.matrix.T.tocsr())]:
            for name in self.graph_names['training',role]:
                previous=getattr(self,name)
                indices,weights=visit_graph(adjacency,self.rng,self.walks,self.traversals,self.termination,self.neighbors)
                graph=torch.sparse_coo_tensor(torch.as_tensor(indices,dtype=torch.long,device=previous.device),
                    torch.as_tensor(weights,dtype=previous.dtype,device=previous.device),previous.shape).coalesce()
                setattr(self,name,graph)

    def role_encode(self,role):
        raw=self.user_embedding.weight if role=='user' else self.item_embedding.weight
        hidden=raw
        mode='training' if self.training else 'evaluation'
        for layer,name in zip(self.convolutions,self.graph_names[mode,role]):
            hidden=layer(hidden,getattr(self,name))
        # This follows the library example residual, not the paper final MLP.
        return raw+hidden

    def encode(self):
        users,items=self.role_encode('user'),self.role_encode('item')
        ones_user,ones_item=torch.ones_like(users[:,:1]),torch.ones_like(items[:,:1])
        return (torch.cat([users,self.user_bias,ones_user],1),
                torch.cat([items,ones_item,self.item_bias],1))

    def loss(self,users,positives,negatives,regularization):
        all_users,all_items=self.encode()
        gap=(all_users[users]*(all_items[positives]-all_items[negatives])).sum(1)
        main=F.relu(self.margin-gap).mean()
        penalty=.5*regularization*sum(value.square().sum() for value in self.parameters())
        return main+penalty,{'mainLoss':main,'regLoss':penalty}
