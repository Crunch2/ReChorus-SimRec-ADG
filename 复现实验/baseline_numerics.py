"""Log-space forms of the released HCCF and NCL objective equations."""
import math
import torch
import torch.nn.functional as F


def hccf_contrast(left,right,nodes,temperature):
    # Preserve BOTH source offsets: +1e-8 before normalization and +1e-8
    # after the denominator's exponential sum. There is no numerator offset.
    a=F.normalize(left+1e-8,p=2)[nodes]
    b=F.normalize(right+1e-8,p=2)[nodes]
    positive=(a*b).sum(-1)/temperature
    partition=torch.logsumexp(a@b.T/temperature,dim=1)
    denominator=torch.logaddexp(partition,torch.full_like(partition,math.log(1e-8)))
    return (denominator-positive).mean()


def hccf_losses(self,users,positive,negative,graph,keep_rate):
    encoded,local,hyper=self.forward(graph,keep_rate)
    all_users,all_items=encoded[:self.uEmbeds.shape[0]],encoded[self.uEmbeds.shape[0]:]
    gap=(all_users[users]*(all_items[positive]-all_items[negative])).sum(-1)
    main=F.softplus(-gap).mean()
    contrast=main.new_zeros(())
    for a,b in zip(local,hyper):
        # Source detaches the complete local branch before both role terms.
        a=a.detach()
        size=self.uEmbeds.shape[0]
        contrast=contrast+hccf_contrast(a[:size],b[:size],torch.unique(users),self._stable_temperature)
        contrast=contrast+hccf_contrast(a[size:],b[size:],torch.unique(positive),self._stable_temperature)
    return main,contrast


def ncl_prototype(self,embedding,users,items):
    outputs=[]
    all_users,all_items=torch.split(embedding,[self.n_users,self.n_items])
    for values,indices,assignment,centroids in [
        (all_users,users,self.user_2cluster,self.user_centroids),
        (all_items,items,self.item_2cluster,self.item_centroids),
    ]:
        anchor=F.normalize(values[indices])
        positive=(anchor*centroids[assignment[indices]]).sum(1)/self.ssl_temp
        partition=torch.logsumexp(anchor@centroids.T/self.ssl_temp,dim=1)
        outputs.append((partition-positive).sum())
    return self.proto_reg*(outputs[0]+outputs[1])
