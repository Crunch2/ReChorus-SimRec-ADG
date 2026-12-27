"""Isolated CPU Faiss worker: deliberately does not import PyTorch."""
from pathlib import Path
import argparse
import numpy as np
import faiss

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',required=True)
p.add_argument('--output',required=True)
p.add_argument('--clusters',type=int,required=True)
args=p.parse_args()
faiss.omp_set_num_threads(4)
result={}
with np.load(args.input) as arrays:
    for name in ['users','items']:
        values=np.ascontiguousarray(arrays[name],dtype=np.float32)
        clustering=faiss.Kmeans(d=values.shape[1],k=args.clusters,gpu=False,seed=1234,niter=25)
        clustering.train(values)
        _,labels=clustering.index.search(values,1)
        result[name+'_centroids']=clustering.centroids
        result[name+'_labels']=labels[:,0]
np.savez(args.output,**result)
