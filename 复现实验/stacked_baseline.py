"""STAR-GCN author-architecture port for the fixed implicit-feedback protocol."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class StarEncoder(nn.Module):
    def __init__(self,dimension,dropout):
        super().__init__()
        self.dropout=dropout
        self.message=nn.ModuleDict({key:nn.Linear(dimension,dimension) for key in ['user','item']})
        self.output=nn.ModuleDict({key:nn.Linear(dimension,dimension) for key in ['user','item']})

    def forward(self,inputs,support):
        result={}
        for key,other,graph in [('user','item',support),('item','user',support.transpose(0,1))]:
            # Author applies the affine map (including bias) BEFORE pooling.
            neighbors=self.message[key](F.dropout(inputs[other],self.dropout,self.training))
            hidden=F.leaky_relu(torch.sparse.mm(graph,neighbors),.1)
            result[key]=F.leaky_relu(self.output[key](F.dropout(hidden,self.dropout,self.training)),.1)
        return result


class StarBlock(nn.Module):
    def __init__(self,dimension,dropout):
        super().__init__()
        self.encoder=StarEncoder(dimension,dropout)
        self.decoder=nn.ModuleDict({key:nn.Sequential(nn.Linear(dimension,dimension),nn.LeakyReLU(.1),
            nn.Linear(dimension,dimension)) for key in ['user','item']})
        self.rating=nn.ModuleDict({key:nn.Linear(dimension,dimension) for key in ['user','item']})


class STAR_GCN(nn.Module):
    def __init__(self,matrix,dimension,blocks,dropout,reconstruction_weight,seed,device):
        super().__init__()
        self.n_users,self.n_items=matrix.shape
        self.user_embedding=nn.Embedding(self.n_users,dimension)
        self.item_embedding=nn.Embedding(self.n_items,dimension)
        self.blocks=nn.ModuleList(StarBlock(dimension,dropout) for _ in range(blocks))
        self.reconstruction_weight=reconstruction_weight
        self.mask_fraction,self.p_zero=.1,0.
        self.rng=np.random.RandomState(seed)
        self.gradient_clip=1.
        coo=matrix.tocoo()
        order=np.argsort(coo.row.astype(np.int64)*self.n_items+coo.col)
        row,column=coo.row[order],coo.col[order]
        self.register_buffer('edge_index',torch.as_tensor(np.vstack([row,column]),dtype=torch.long,device=device))
        self.register_buffer('edge_codes',torch.as_tensor(row.astype(np.int64)*self.n_items+column,dtype=torch.long,device=device))
        for module in self.modules():
            if isinstance(module,(nn.Linear,nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module,nn.Linear):nn.init.zeros_(module.bias)

    def support(self,users=None,positives=None):
        edges=self.edge_index
        # Source removes the current positive pairs unless they are the entire
        # training edge set. Both graph directions use the same removed pairs.
        if users is not None and users.numel()<edges.shape[1]:
            indices=torch.searchsorted(self.edge_codes,users*self.n_items+positives)
            keep=torch.ones(edges.shape[1],dtype=torch.bool,device=edges.device)
            keep[indices]=False
            edges=edges[:,keep]
        row,column=edges
        dtype=self.user_embedding.weight.dtype
        degree_user=torch.bincount(row,minlength=self.n_users).to(dtype)
        degree_item=torch.bincount(column,minlength=self.n_items).to(dtype)
        weights=(degree_user[row]*degree_item[column]).rsqrt()
        return torch.sparse_coo_tensor(edges,weights,(self.n_users,self.n_items))

    def sample_reconstruction(self):
        noises,selected={},{}
        for key,size in [('user',self.n_users),('item',self.n_items)]:
            order=self.rng.permutation(np.arange(size))
            count=int(np.ceil(self.mask_fraction*size))
            chosen,remaining=order[:count],order[count:]
            selected[key]=chosen
            kind=self.rng.multinomial(1,[self.p_zero,1-self.p_zero],size=count)
            noise=-np.ones(size,dtype=np.int32)
            noise[remaining]=remaining
            noise[chosen]=(kind*np.stack([-np.ones(chosen.shape),chosen],axis=1)).sum(1).astype(np.int32)
            noises[key]=noise
        return noises,selected

    def forward_blocks(self,support=None,noises=None):
        if support is None:support=self.support()
        inputs={'user':self.user_embedding.weight,'item':self.item_embedding.weight}
        if noises is not None:
            masked={}
            for key,table in inputs.items():
                ids=torch.as_tensor(noises[key],device=table.device,dtype=torch.long)
                masked[key]=table[ids.clamp_min(0)]*(ids!=-1)[:,None]
            inputs=masked
        ratings,reconstructions=[],[]
        for index,block in enumerate(self.blocks):
            encoded=block.encoder(inputs,support)
            ratings.append({key:block.rating[key](encoded[key]) for key in ['user','item']})
            # Last decoder is needed for the auxiliary training target only.
            if self.training or index<len(self.blocks)-1:
                reconstructed={key:block.decoder[key](encoded[key]) for key in ['user','item']}
                reconstructions.append(reconstructed)
                inputs=reconstructed
        return ratings,reconstructions

    def encode(self):
        ratings,_=self.forward_blocks()
        return ratings[-1]['user'],ratings[-1]['item']

    def loss(self,users,positives,negatives,regularization):
        noises,selected=self.sample_reconstruction()
        ratings,reconstructions=self.forward_blocks(self.support(users,positives),noises)
        main=sum(F.softplus(-(value['user'][users]*(value['item'][positives]-value['item'][negatives])).sum(1)).mean()
                 for value in ratings)
        reconstruction=main.new_zeros(())
        raw={'user':self.user_embedding.weight,'item':self.item_embedding.weight}
        for value in reconstructions:
            for key in ['user','item']:
                ids=torch.as_tensor(selected[key],device=raw[key].device,dtype=torch.long)
                # The author's learned target participates in autograd.
                reconstruction=reconstruction+(raw[key][ids]-value[key][ids]).square().sum(1).mean()
        reconstruction=reconstruction*self.reconstruction_weight
        penalty=.5*regularization*sum(parameter.square().sum() for parameter in self.parameters())
        return main+reconstruction+penalty,{'mainLoss':main,'selfContrast':reconstruction,'regLoss':penalty}

    def clip_gradients(self):
        gradients=[p.grad for p in self.parameters() if p.grad is not None]
        norm=torch.stack([value.norm() for value in gradients]).norm()
        scale=(self.gradient_clip/norm.clamp_min(self.gradient_clip))
        for value in gradients:value.mul_(scale)
        return norm
