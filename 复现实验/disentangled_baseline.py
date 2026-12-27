"""DGCF_v1 author-computation port, with explicit isolated-node extension."""
import random
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from routing_numerics import weighted_spmm


def tf_normalize(value):
    # TF l2_normalize uses epsilon on the squared norm.
    return value * value.square().sum(1,keepdim=True).clamp_min(1e-12).rsqrt()


def distance_correlation(left,right):
    def centered(value):
        norm=value.square().sum(1,keepdim=True)
        distance=(norm-2*(value@value.T)+norm.T).clamp_min(0).add(1e-8).sqrt()
        return distance-distance.mean(0,keepdim=True)-distance.mean(1,keepdim=True)+distance.mean()
    def covariance(a,b):
        return (a.mul(b).sum()/(a.shape[0]*a.shape[0])).clamp_min(0).add(1e-8).sqrt()
    a,b=centered(left),centered(right)
    return covariance(a,b)/((covariance(a,a)*covariance(b,b)).clamp_min(0).sqrt()+1e-10)


class DGCF(nn.Module):
    def __init__(self,matrix,dimension,layers,batch_size,correlation_weight,device,
                 factors=4,iterations=2):
        super().__init__()
        if dimension%factors or not 1<=layers<=3 or iterations<1:
            raise ValueError('DGCF needs divisible factors, 1..3 source layers and positive routing iterations.')
        self.n_users,self.n_items=matrix.shape
        self.layers,self.factors,self.iterations=layers,factors,iterations
        self.batch_size,self.correlation_weight=batch_size,correlation_weight
        self.routing_backend='edge_value_gradient_chunks'
        self.user_embedding=nn.Embedding(self.n_users,dimension)
        self.item_embedding=nn.Embedding(self.n_items,dimension)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        plain=sp.bmat([[None,matrix],[matrix.T,None]],format='coo')
        self.register_buffer('edge_index',torch.as_tensor(np.vstack([plain.row,plain.col]),dtype=torch.long,device=device))
        # Source training-loop rule, independent of the current partial batch.
        source_batches=matrix.nnz//batch_size+1
        self.correlation_sample_count=min(self.n_users,self.n_items,
            max(1,int(max(self.n_users/source_batches,self.n_items/source_batches))))

    def encode(self,return_distributions=False):
        hidden=torch.cat([self.user_embedding.weight,self.item_embedding.weight],0)
        outputs=[hidden]
        logits=hidden.new_ones((self.factors,self.edge_index.shape[1]))
        heads,tails=self.edge_index
        nodes=hidden.shape[0]
        distributions=[]
        for layer in range(self.layers):
            factors=hidden.chunk(self.factors,1)
            for iteration in range(self.iterations):
                probabilities=logits.softmax(0)
                propagated,updates=[],[]
                for index,values in enumerate(probabilities):
                    degree=values.new_zeros(nodes).index_add(0,heads,values)
                    # The public SimRec split retains nodes absent from train.
                    # Define their graph message as zero. Connected-node algebra
                    # matches the author's reciprocal sqrt, with no epsilon.
                    inverse=degree.masked_fill(degree==0,1).rsqrt().masked_fill(degree==0,0)
                    # DGCF_v1 uses ROW degree on BOTH sides even after edge
                    # directions acquire different routing scores.
                    inputs=inverse[:,None]*factors[index]
                    if getattr(self,'routing_backend','native_sparse')=='edge_value_gradient_chunks':
                        aggregated=weighted_spmm(self.edge_index,values,inputs,nodes)
                    else:
                        # Existing native checkpoints retain their original
                        # differentiation backend when resumed or evaluated.
                        adjacency=torch.sparse_coo_tensor(self.edge_index,values,(nodes,nodes))
                        aggregated=torch.sparse.mm(adjacency,inputs)
                    message=inverse[:,None]*aggregated
                    propagated.append(message)
                    # The final update cannot affect any returned embedding.
                    if layer<self.layers-1 or iteration<self.iterations-1:
                        updates.append((tf_normalize(message[heads])*tf_normalize(factors[index][tails]).tanh()).sum(1))
                if updates:
                    logits=logits+torch.stack(updates)
            hidden=torch.cat(propagated,1)
            outputs.append(hidden)
            distributions.append(probabilities)
        combined=torch.stack(outputs,1).mean(1)
        encoded=(combined[:self.n_users],combined[self.n_users:])
        return (*encoded,distributions) if return_distributions else encoded

    def correlation_loss(self,users,items):
        factors=torch.cat([users,items],0).chunk(self.factors,1)
        # Preserve the released v1 objective: adjacent pairs only, divided by
        # K*(K+1)/2. This is recorded separately from generic all-pair dCor.
        penalty=sum(distance_correlation(a,b) for a,b in zip(factors,factors[1:]))
        return penalty/((self.factors+1.)*self.factors/2)

    def loss(self,users,positives,negatives,regularization,correlation_users=None,correlation_items=None):
        all_users,all_items=self.encode()
        gap=(all_users[users]*(all_items[positives]-all_items[negatives])).sum(1)
        main=F.softplus(-gap).mean()
        penalty=regularization*(self.user_embedding(users).square().sum()+
            self.item_embedding(positives).square().sum()+self.item_embedding(negatives).square().sum())/(2*self.batch_size)
        correlation=main.new_zeros(())
        if self.correlation_weight>=1e-9:
            if correlation_users is None:
                correlation_users=random.sample(range(self.n_users),self.correlation_sample_count)
            if correlation_items is None:
                correlation_items=random.sample(range(self.n_items),self.correlation_sample_count)
            correlation=self.correlation_weight*self.correlation_loss(all_users[correlation_users],all_items[correlation_items])
        return main+penalty+correlation,{'mainLoss':main,'regLoss':penalty,'selfContrast':correlation}
