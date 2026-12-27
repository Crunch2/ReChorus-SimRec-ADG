"""ASCII module name keeps original-model checkpoints compatible with pickle protocol 2."""
from pathlib import Path
import ast
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
import torch.sparse as torch_sp
from Params import args
from StableOps import row_logsumexp
from additional_baselines import BiasMF, NeuMF, FixedGraphDataset
from graph_baselines import NGCF, LRGCCF
from autoencoder_baselines import UserAutoRec, GCMC
from disentangled_baseline import DGCF
from stacked_baseline import STAR_GCN
from walk_baseline import PinSageID
from baseline_numerics import hccf_losses, ncl_prototype

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'阅读材料/对照方法代码'
t=torch
init=nn.init.xavier_uniform_
xavier_uniform_=nn.init.xavier_uniform_
constant_=nn.init.constant_
BasicDataset=object
world=SimpleNamespace(cprint=lambda message: None)


def get_initializer(name):
    if name not in ['xavier_uniform','xavier_uniform_']:
        raise ValueError('This adapter fixes the Xavier uniform initializer.')
    return nn.init.xavier_uniform_


def inner_product(left,right):
    return (left*right).sum(-1)


class GeneralRecommender(nn.Module):
    """The original NCL class only needs these fixed-split dataset attributes."""
    def __init__(self,config,dataset):
        super().__init__()
        self.n_users,self.n_items=dataset.shape
        self.device=config['device']
        self.USER_ID,self.ITEM_ID,self.NEG_ITEM_ID='user_id','item_id','neg_item_id'
        self._provided_graph=dataset.graph


InputType=SimpleNamespace(PAIRWISE='pairwise')


def extract(file,names,rename=None,quiet=False):
    tree=ast.parse(file.read_text(encoding='utf-8'))
    selected=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names]
    assert len(selected)==len(names),(file,names)
    mapping=rename or {}
    class Renamer(ast.NodeTransformer):
        def visit_Expr(self,node):
            if quiet and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='print':
                return ast.copy_location(ast.Pass(),node)
            return self.generic_visit(node)
        def visit_Name(self,node):
            node.id=mapping.get(node.id,node.id)
            return node
        def visit_ClassDef(self,node):
            node.name=mapping.get(node.name,node.name)
            return self.generic_visit(node)
    body=Renamer().visit(ast.Module(body=selected,type_ignores=[]))
    exec(compile(ast.fix_missing_locations(body),str(file),'exec'),globals())


extract(VENDOR/'RecBole-v1.0.0-辅助函数/loss.py',['BPRLoss','EmbLoss'])
extract(VENDOR/'RecBole-v1.0.0-辅助函数/init.py',['xavier_uniform_initialization'])
extract(VENDOR/'SGL-Torch/model/general_recommender/SGL.py',['_LightGCN'],{'_LightGCN':'_NativeSGL'})
extract(VENDOR/'HCCF/torchVersion/Utils/Utils.py',['innerProduct','pairPredict','calcRegLoss','contrastLoss'])
extract(VENDOR/'HCCF/torchVersion/Model.py',['Model','GCNLayer','HGNNLayer','SpAdjDropEdge'],
        {'Model':'_NativeHCCF','GCNLayer':'_HCCFGCN','HGNNLayer':'_HCCFHGNN','SpAdjDropEdge':'_HCCFDrop'})
extract(VENDOR/'NCL/ncl.py',['NCL'],{'NCL':'_NativeNCL'})
extract(VENDOR/'LightGCN-PyTorch/code/model.py',['BasicModel','LightGCN'],
        {'BasicModel':'_LightGCNBasic','LightGCN':'_NativeLightGCN'},quiet=True)
extract(VENDOR/'SELFRec-framework/util/loss_torch.py',['l2_reg_loss','InfoNCE','batch_softmax_loss'])
extract(VENDOR/'SELFRec-framework/model/graph/SSL4Rec.py',['DNN_Encoder'],{'DNN_Encoder':'_FrameworkSSL4Rec'})


def ncl_graph(self):
    return self._provided_graph


def ncl_e_step(self):
    # PyTorch and the Windows Faiss wheel link different OpenMP runtimes.
    # Compute the same CPU Faiss clustering in a process that does not import torch.
    parent=(ROOT/'.cache/clustering').resolve()
    parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='ncl_',dir=parent)).resolve()
    assert temporary.parent==parent and temporary.is_relative_to(ROOT.resolve())
    try:
        np.savez(temporary/'input.npz',users=self.user_embedding.weight.detach().cpu().numpy(),items=self.item_embedding.weight.detach().cpu().numpy())
        command=[sys.executable,str(ROOT/'复现实验/faiss_cluster.py'),'--input',str(temporary/'input.npz'),
                 '--output',str(temporary/'output.npz'),'--clusters',str(self.k)]
        process=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',
                               env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'4'},creationflags=subprocess.CREATE_NO_WINDOW)
        if process.returncode:
            raise RuntimeError('Faiss clustering process failed: '+process.stderr)
        with np.load(temporary/'output.npz') as result:
            self.user_centroids=F.normalize(torch.as_tensor(result['users_centroids'],device=self.device),p=2,dim=1)
            self.item_centroids=F.normalize(torch.as_tensor(result['items_centroids'],device=self.device),p=2,dim=1)
            self.user_2cluster=torch.as_tensor(result['users_labels'],dtype=torch.long,device=self.device)
            self.item_2cluster=torch.as_tensor(result['items_labels'],dtype=torch.long,device=self.device)
    finally:
        shutil.rmtree(temporary)


def ncl_ssl(self,current,previous,users,items):
    total=[]
    for left,right,ids in [(current[:self.n_users],previous[:self.n_users],users),
                          (current[self.n_users:],previous[self.n_users:],items)]:
        anchor=F.normalize(left[ids]);candidates=F.normalize(right)
        positive=(anchor*candidates[ids]).sum(-1)/self.ssl_temp
        total.append((row_logsumexp(anchor,candidates,self.ssl_temp,args.candidate_chunk)-positive).sum())
    return self.ssl_reg*(total[0]+self.alpha*total[1])


_NativeNCL.get_norm_adj_mat=ncl_graph
_NativeNCL.e_step=ncl_e_step
_NativeNCL.ssl_layer_loss=ncl_ssl
_NativeNCL.ProtoNCE_loss=ncl_prototype
_NativeHCCF.calcLosses=hccf_losses


def normalized_graph(matrix,device,algorithm='sgl'):
    graph=sp.bmat([[None,matrix],[matrix.T,None]],format='csr',dtype=np.float64 if algorithm in ['hccf','ngcf','gccf'] else np.float32)
    if algorithm in ['ngcf','gccf']:
        graph=graph+sp.eye(graph.shape[0],format='csr',dtype=graph.dtype)
    degree=np.asarray(graph.sum(1)).reshape(-1)
    if algorithm=='ncl':
        degree=degree.astype(np.float64)+1e-7
    inverse=np.zeros_like(degree)
    np.power(degree,-1 if algorithm=='ngcf' else -.5,out=inverse,where=degree>0)
    graph=(sp.diags(inverse)@graph if algorithm=='ngcf' else sp.diags(inverse)@graph@sp.diags(inverse)).tocoo()
    return torch.sparse_coo_tensor(torch.as_tensor(np.vstack([graph.row,graph.col]),dtype=torch.long),
                                   torch.as_tensor(graph.data,dtype=torch.float32),graph.shape,device=device).coalesce()


class BaselineWrapper(nn.Module):
    def __init__(self,cfg,handler):
        super().__init__()
        cfg['gnn_layer']=cfg['baseline_layers']
        self.is_baseline=True
        self.settings=cfg.copy()
        self.name=cfg['baseline']
        self.settings['gnn_layer']=cfg['baseline_layers']
        self.configure()
        self.train_matrix=handler.loadOneFile(handler.trnfile).tocsr()
        self.graph=normalized_graph(self.train_matrix,cfg['device'],self.name) if self.name not in ['biasmf','neumf','autorec','dgcf','stgcn','slrec','pinsage'] else None
        if self.name=='sgl':
            self.core=_NativeSGL(args.user,args.item,cfg['latdim'],self.graph,cfg['baseline_layers'])
            self.core.reset_parameters(init_method='xavier_uniform')
        elif self.name=='hccf':
            self.core=_NativeHCCF()
        elif self.name=='ncl':
            config=dict(device=cfg['device'],embedding_size=cfg['latdim'],n_layers=cfg['baseline_layers'],reg_weight=cfg['reg'],
                        ssl_temp=cfg['baseline_temp'],ssl_reg=cfg['baseline_ssl'],hyper_layers=1,alpha=1.,
                        proto_reg=cfg['baseline_proto'],num_clusters=cfg['baseline_clusters'])
            dataset=SimpleNamespace(shape=self.train_matrix.shape,graph=self.graph,inter_matrix=lambda form:self.train_matrix.tocoo())
            self.core=_NativeNCL(config,dataset)
        elif self.name=='lightgcn':
            config=dict(latent_dim_rec=cfg['latdim'],lightGCN_n_layers=cfg['baseline_layers'],
                        keep_prob=1-cfg['baseline_dropout'],A_split=False,pretrain=0,
                        dropout=int(cfg['baseline_dropout']>0))
            self.core=_NativeLightGCN(config,FixedGraphDataset(self.train_matrix,self.graph))
            nn.init.xavier_uniform_(self.core.embedding_user.weight)
            nn.init.xavier_uniform_(self.core.embedding_item.weight)
        elif self.name=='biasmf':
            self.core=BiasMF(args.user,args.item,cfg['latdim'])
        elif self.name=='neumf':
            self.core=NeuMF(args.user,args.item,cfg['latdim'])
        elif self.name=='ngcf':
            self.core=NGCF(args.user,args.item,cfg['latdim'],cfg['baseline_layers'],self.graph,cfg['baseline_dropout'],cfg['batch'])
        elif self.name=='gccf':
            self.core=LRGCCF(args.user,args.item,cfg['latdim'],cfg['baseline_layers'],self.graph)
        elif self.name=='autorec':
            self.core=UserAutoRec(self.train_matrix,cfg['latdim'],cfg['device'])
        elif self.name=='gcmc':
            self.core=GCMC(args.user,args.item,cfg['latdim'],self.graph,cfg['baseline_dropout'])
        elif self.name=='dgcf':
            self.core=DGCF(self.train_matrix,cfg['latdim'],cfg['baseline_layers'],cfg['batch'],cfg['baseline_ssl'],cfg['device'])
        elif self.name=='stgcn':
            self.core=STAR_GCN(self.train_matrix,cfg['latdim'],cfg['baseline_layers'],cfg['baseline_dropout'],cfg['baseline_ssl'],cfg['seed'],cfg['device'])
        elif self.name=='slrec':
            self.core=_FrameworkSSL4Rec(SimpleNamespace(user_num=args.user,item_num=args.item),cfg['latdim'],cfg['baseline_dropout'],cfg['baseline_temp'])
            # The framework uses 1024/128 internally; the declared SimRec
            # capacity adaptation fixes both tower projections to latdim.
            for role in ['user_tower','item_tower']:
                tower=nn.Sequential(nn.Linear(cfg['latdim'],cfg['latdim']),nn.ReLU(True),
                    nn.Linear(cfg['latdim'],cfg['latdim']),nn.Tanh())
                for layer in tower:
                    if isinstance(layer,nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
                setattr(self.core,role,tower)
        elif self.name=='pinsage':
            self.core=PinSageID(self.train_matrix,cfg['latdim'],cfg['baseline_layers'],cfg['baseline_dropout'],cfg['seed'],cfg['device'])
        else:
            raise ValueError('Unknown baseline: '+self.name)
        cfg['baseline_source']='original author model classes, fixed-split/data/evaluation adapter'
        cfg['baseline_adapter_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        sources={'sgl':[VENDOR/'SGL-Torch/model/general_recommender/SGL.py'],
                 'hccf':[VENDOR/'HCCF/torchVersion/Model.py',VENDOR/'HCCF/torchVersion/Utils/Utils.py'],
                 'ncl':[VENDOR/'NCL/ncl.py',VENDOR/'RecBole-v1.0.0-辅助函数/loss.py',VENDOR/'RecBole-v1.0.0-辅助函数/init.py'],
                 'lightgcn':[VENDOR/'LightGCN-PyTorch/code/model.py',VENDOR/'LightGCN-PyTorch/code/dataloader.py'],
                 'biasmf':[], 'neumf':[VENDOR/'NCF-author/NeuMF.py'],
                 'ngcf':[VENDOR/'NGCF-author/NGCF/NGCF.py',VENDOR/'NGCF-author/NGCF/utility/load_data.py',VENDOR/'NGCF-author/NGCF/utility/parser.py'],
                 'gccf':[VENDOR/'LR-GCCF-author/code/train_gowalla.py',VENDOR/'LR-GCCF-author/code/train_amazons.py'],
                 'autorec':[VENDOR/'AutoRec-author/nn/autorec/ae.py',VENDOR/'AutoRec-author/nn/autorec/lossDeriv.py',VENDOR/'AutoRec-author/nn/autorec/config/1M/1MU.yaml'],
                 'gcmc':[VENDOR/'GCMC-author/gcmc/model.py',VENDOR/'GCMC-author/gcmc/layers.py',VENDOR/'GCMC-author/gcmc/preprocessing.py',VENDOR/'GCMC-author/gcmc/initializations.py'],
                 'dgcf':[VENDOR/'DGCF-author/DGCF_v1/DGCF.py',VENDOR/'DGCF-author/DGCF_v1/utility/parser.py',VENDOR/'DGCF-author/DGCF_v1/utility/load_data.py'],
                 'stgcn':[VENDOR/'STAR-GCN-author/experiments/STAR-GCN.py',VENDOR/'STAR-GCN-author/experiments/cfg/transductive_ml_100k.yml',VENDOR/'STAR-GCN-author/mxgraph/layers/aggregators.py',VENDOR/'STAR-GCN-author/mxgraph/layers/layers.py',VENDOR/'STAR-GCN-author/mxgraph/iterators.py',VENDOR/'STAR-GCN-author/GraphSampler/graph_sampler.cpp'],
                 'slrec':[VENDOR/'SELFRec-framework/model/graph/SSL4Rec.py',VENDOR/'SELFRec-framework/util/loss_torch.py',VENDOR/'SELFRec-framework/conf/SSL4Rec.yaml'],
                 'pinsage':[VENDOR/'DGL-PinSage-reference/examples/pytorch/pinsage/layers.py',VENDOR/'DGL-PinSage-reference/examples/pytorch/pinsage/model.py',VENDOR/'DGL-PinSage-reference/examples/pytorch/pinsage/README.md',VENDOR/'DGL-PinSage-reference/python/dgl/sampling/pinsage.py',VENDOR/'DGL-PinSage-reference/src/graph/sampling/randomwalks/randomwalk_cpu.cc']}[self.name]
        cfg['baseline_original_source_sha256']={str(file.relative_to(VENDOR)):hashlib.sha256(file.read_bytes()).hexdigest() for file in sources}
        cfg['baseline_graph']='training graph without self-loops; original per-model normalization'
        cfg['baseline_clustering']='Faiss CPU 1.9.0, 25 iterations, seed1234' if self.name=='ncl' else None
        if self.name in ['hccf','ncl']:
            cfg['baseline_numerics_sha256']=hashlib.sha256((ROOT/'复现实验/baseline_numerics.py').read_bytes()).hexdigest()
            cfg['baseline_numerics']='source objective in log space: HCCF keeps normalization/denominator epsilons and detached local branch, softplus BPR; NCL prototype logsumexp without extra epsilon'
        if self.name in ['biasmf','neumf']:
            cfg['baseline_graph']='no graph; fixed train-only negative sampler'
            cfg['baseline_port_sha256']=hashlib.sha256((ROOT/'复现实验/additional_baselines.py').read_bytes()).hexdigest()
            cfg['baseline_source']=('Koren et al. 2009 Eq.4, paper-formula PyTorch implementation with implicit BPR objective'
                                    if self.name=='biasmf' else 'PyTorch port of author Keras NeuMF get_model; unpretrained; BCE with four unseen negatives')
        if self.name=='lightgcn':
            cfg['baseline_initialization']='Xavier uniform per SimRec A.2; author normal initialization replaced explicitly'
        if self.name=='neumf':
            cfg['baseline_neumf_architecture']={'gmf_dim':cfg['latdim'],'mlp_embedding_dim':cfg['latdim'],
                                               'dense_widths':[cfg['latdim'],max(1,cfg['latdim']//2),max(1,cfg['latdim']//4)],
                                               'negative_count':4,'pretrain':False,'initialization':'Xavier uniform per SimRec A.2'}
        if self.name in ['ngcf','gccf']:
            cfg['baseline_port_sha256']=hashlib.sha256((ROOT/'复现实验/graph_baselines.py').read_bytes()).hexdigest()
            cfg['baseline_source']='author computation port with configurable layers/L2 and fixed split/evaluation'
            cfg['baseline_graph']=('author parser default adj_type=norm: row-normalized (A+I), node_dropout_flag=0'
                                   if self.name=='ngcf' else 'author symmetric normalization of A+I with degree d+1')
            cfg['baseline_aggregation']='concatenate raw embedding and all propagation outputs'
            cfg['baseline_regularization']=('propagated batch embeddings, half squared sum / configured batch_size'
                                             if self.name=='ngcf' else 'propagated batch embeddings, squared sum / actual batch_size')
            cfg['baseline_dropout_mode']='message feature dropout' if self.name=='ngcf' else 'none'
            cfg['baseline_initialization']='Xavier uniform per SimRec A.2; NGCF biases also Xavier' if self.name=='ngcf' else 'Xavier uniform per SimRec A.2, replacing author normal initialization'
            cfg['baseline_sampling']='one shuffled pass over the fixed training interactions per epoch, uniform unseen item per positive'
            if self.name=='ngcf':
                cfg['baseline_original_sampling']='author standalone sampler chooses users uniformly then a positive item; replaced by shared fixed-edge loader'
        if self.name in ['autorec','gcmc']:
            cfg['baseline_port_sha256']=hashlib.sha256((ROOT/'复现实验/autoencoder_baselines.py').read_bytes()).hexdigest()
            cfg['baseline_source']='original author architecture port; implicit BPR as specified in SimRec A.2'
            cfg['baseline_sampling']='shuffled fixed training interactions, one uniformly sampled unseen item per positive'
            cfg['baseline_initialization']='Xavier weights and zero biases per recorded SimRec adaptation'
            cfg['baseline_regularization']='full encoder/decoder weights squared sum times L2/2, no biases' if self.name=='autorec' else 'starting L2=0 as author objective; optional full-parameter squared sum times L2/2'
        if self.name=='autorec':
            cfg['baseline_graph']='training interaction rows as encoder input; sparse-dense multiply; no message passing'
            cfg['baseline_architecture']={'orientation':'user','layers':'input-sigmoid hidden-linear output','hidden_dimension':cfg['latdim'],'binary_hidden':False,'output_clipping':False,'biases':True}
        if self.name=='gcmc':
            cfg['baseline_graph']='one positive relation, symmetric-normalized bipartite support, no self loops'
            cfg['baseline_architecture']={'node_input':'block one-hot IDs folded into shared projection','gcn_width':cfg['latdim'],'dense_width':cfg['latdim'],'encoder_activation':'ReLU','dense_activation':'identity','shared_user_item_weights':True,'decoder':'two full bilinear bases and one raw relation logit','side_features':False}
            cfg['baseline_dropout_mode']='node-wise one-hot input mask and element-wise hidden dropout; decoder dropout zero'
        if self.name=='dgcf':
            cfg['baseline_routing_backend']=self.core.routing_backend
            cfg['baseline_routing_numerics_sha256']=hashlib.sha256((ROOT/'复现实验/routing_numerics.py').read_bytes()).hexdigest()
            cfg['baseline_port_sha256']=hashlib.sha256((ROOT/'复现实验/disentangled_baseline.py').read_bytes()).hexdigest()
            cfg['baseline_source']='DGCF_v1 original routing, mean aggregation, raw-row BPR L2 and released distance-correlation objective'
            cfg['baseline_architecture']={'factors':4,'routing_iterations':2,'pick':False,'routing_scores':'reset to ones per forward, carried across layers','aggregation':'mean of raw and all layer outputs'}
            cfg['baseline_graph']='plain directed bipartite edge list, no self loops; dynamic factor softmax; row degree on both normalization sides'
            cfg['baseline_regularization']='half raw sampled-row squared sum / configured batch_size'
            cfg['baseline_correlation']={'weight_argument':'baseline_ssl','factor_pairs':'adjacent only','divisor':'K*(K+1)/2','sample_count_per_role':self.core.correlation_sample_count,'sampling':'Python random.sample without replacement, author floor(E/B)+1 count rule'}
            cfg['baseline_sampling']='one shuffled fixed-edge pass; original standalone code samples users uniformly'
            cfg['baseline_isolated_nodes']='zero inverse degree and zero propagated message; original reciprocal sqrt is undefined for training-isolated nodes'
            cfg['baseline_initialization']='Xavier uniform as author and SimRec A.2'
            cfg['baseline_dropout_mode']='none'
        if self.name=='stgcn':
            cfg['baseline_port_sha256']=hashlib.sha256((ROOT/'复现实验/stacked_baseline.py').read_bytes()).hexdigest()
            cfg['baseline_source']='STAR-GCN original encoder/decoder and intermediate supervision port, implicit BPR adaptation'
            cfg['baseline_architecture']={'autoencoder_blocks':cfg['baseline_layers'],'gcn_layers_per_block':1,'widths':'all projection/hidden/embedding widths set to latdim','activation':'LeakyReLU .1','parameter_sharing':False,'side_features':False,'prediction':'last block role-specific linear projections and dot product'}
            cfg['baseline_graph']='train-only bipartite symmetric support, no self loops; current positive batch edges removed and degrees recomputed'
            cfg['baseline_reconstruction']={'weight_argument':'baseline_ssl','node_fraction':.1,'P_ZERO':0.,'targets':'learned raw embeddings, gradient retained','scope':'sum of per-role mean squared vector distances, summed over blocks','rng':'private NumPy RandomState(seed), serialized with model'}
            cfg['baseline_regularization']='starting L2=0 per author transductive config; optional full-parameter squared sum times L2/2'
            cfg['baseline_initialization']='Xavier weights, zero biases; replaces author raw embedding Uniform(.1)'
            cfg['baseline_gradient_clip']=1.
            cfg['baseline_sampling']='shuffled fixed-edge positives and one unseen negative, full-graph tensor computation replaces author requested-node plan pruning'
            cfg['baseline_dropout_mode']='independent feature dropout before message affine map and before output affine map'
        if self.name=='slrec':
            cfg['baseline_source']='SELFRec framework SSL4Rec ID-only adaptation of Yao et al.; not original paper-author code or the unpublished SimRec baseline adapter'
            cfg['baseline_graph']='none; separate user/item two-layer towers from ID embeddings'
            cfg['baseline_architecture']={'user_and_item_towers':[cfg['latdim'],cfg['latdim'],cfg['latdim']],
                'activations':['ReLU','Tanh'],'shared_item_tower_for_SSL':True,'framework_original_widths':[1024,128],
                'initialization':'Xavier weights, zero biases','prediction':'raw tower-output dot product'}
            cfg['baseline_regularization']='framework sum of encoded user/item batch Frobenius norms divided by actual batch size; unsquared norms'
            cfg['baseline_objective']='framework normalized batch softmax with 1e-5 additive probability epsilon, plus item-view InfoNCE; stable log-space evaluation'
            cfg['baseline_dropout_mode']='two independent feature-dropout views on sampled positive-item ID embeddings, followed by the shared item tower'
            cfg['baseline_ssl_sampling']='positive item rows with batch multiplicity, following framework; original paper uniformly samples SSL items and includes correlated metadata-field masking'
            cfg['baseline_unavailable_features']='only interaction IDs are supplied; no correlated categorical-metadata masking is implemented'
        if self.name=='pinsage':
            cfg['baseline_source']='PinSage user/item ID adaptation using DGL library weighted-convolution/reference sampling; not original author code or unpublished SimRec adapter'
            cfg['baseline_port_sha256']=hashlib.sha256((ROOT/'复现实验/walk_baseline.py').read_bytes()).hexdigest()
            cfg['baseline_graph']='separate user-item-user and item-user-item sampled same-role visit graphs; train interactions only'
            cfg['baseline_walk']={'walks':10,'complete_traversals':2,'termination_before_later_traversal':.5,'top_neighbors':3,'ties':'count descending then neighbor ID descending, DGL CPU rule','self_visits':'retained','training_resample':'once per epoch and layer','evaluation':'fixed separately seeded graphs, seed+1000003','rng':'private NumPy RandomState serialized in model'}
            cfg['baseline_architecture']={'convolution_layers':cfg['baseline_layers'],'shared_role_convolutions':True,'width':cfg['latdim'],'layer':'Q-ReLU / visit-weighted mean / concat(neighbors,self) / W-ReLU / unit L2 normalization','final':'ID residual plus graph output, library example convention','bias':'separate user/item additive biases folded into score coordinates'}
            cfg['baseline_objective']='mean max-margin hinge, margin1, on fixed user-positive-negative interaction triplets; optional full-parameter L2/2'
            cfg['baseline_adaptations']='ID user-item ranking replaces library co-item task; once-per-epoch neighborhoods replace on-demand minibatch sampling; no Pinterest content or hard-negative curriculum'
            cfg['baseline_initialization']='Xavier uniform default gain1 and zero biases per SimRec A.2; replaces DGL layer ReLU gain'
            cfg['baseline_dropout_mode']='feature dropout before Q and W, configured rate'

    def configure(self):
        cfg=self.settings
        args.gnn_layer=cfg['baseline_layers']
        args.leaky=.5
        args.hyperNum=128
        args.temp=cfg['baseline_temp']

    @property
    def uEmbeds(self):
        if self.name=='slrec': return self.core.initial_user_emb
        if self.name=='autorec': return self.core.user_features()
        if self.name=='gcmc': return self.core.node_features.weight[:self.core.n_users]
        if self.name=='lightgcn': return self.core.embedding_user.weight
        return self.core.uEmbeds if self.name=='hccf' else (self.core.user_embeddings.weight if self.name=='sgl' else self.core.user_embedding.weight)

    @property
    def iEmbeds(self):
        if self.name=='slrec': return self.core.initial_item_emb
        if self.name=='autorec': return self.core.decoder.weight
        if self.name=='gcmc': return self.core.node_features.weight[self.core.n_users:]
        if self.name=='lightgcn': return self.core.embedding_item.weight
        return self.core.iEmbeds if self.name=='hccf' else (self.core.item_embeddings.weight if self.name=='sgl' else self.core.item_embedding.weight)

    def start_epoch(self,epoch):
        self.configure()
        if self.name=='pinsage':
            self.core.start_epoch()
        if self.name=='sgl':
            matrix=self.train_matrix.tocoo()
            keep=int(matrix.nnz*(1-self.settings['baseline_dropout']))
            self.views=[]
            for _ in range(2):
                ids=np.random.choice(matrix.nnz,size=keep,replace=False)
                selected=sp.coo_matrix((np.ones(keep,dtype=np.float32),(matrix.row[ids],matrix.col[ids])),shape=matrix.shape)
                self.views.append(normalized_graph(selected,self.settings['device']))
        elif self.name=='ncl' and ((epoch-1)%self.settings['baseline_cluster_every']==0 or self.core.user_centroids is None):
            self.core.e_step()

    def encode(self):
        self.configure()
        if self.name=='slrec':
            device=self.uEmbeds.device
            return self.core(torch.arange(self.uEmbeds.shape[0],device=device),torch.arange(self.iEmbeds.shape[0],device=device))
        if self.name=='lightgcn':
            return self.core.computer()
        if self.name=='biasmf':
            return self.core.encode()
        if self.name=='neumf':
            return None
        if self.name in ['ngcf','gccf','autorec','gcmc','dgcf','stgcn','pinsage']:
            return self.core.encode()
        if self.name=='sgl':
            return self.core._forward_gcn(self.graph)
        if self.name=='hccf':
            return self.core.predict(self.graph)
        users,items,_=self.core()
        return users,items

    def score_batch(self,users,encoded=None):
        if self.name=='neumf':
            return self.core.score_all_items(users)
        all_users,all_items=encoded if encoded is not None else self.encode()
        return all_users[users]@all_items.T

    def training_loss(self,ancs,poss,negs):
        self.configure()
        cfg=self.settings
        if self.name=='slrec':
            users,items=self.core(ancs,poss)
            left,right=F.normalize(users,dim=1),F.normalize(items,dim=1)
            score=left@right.T/cfg['baseline_temp']
            log_probability=(left*right).sum(-1)/cfg['baseline_temp']-torch.logsumexp(score,dim=1)
            main=-torch.logaddexp(log_probability,torch.full_like(log_probability,math.log(1e-5))).mean()
            contrast=cfg['baseline_ssl']*self.core.cal_cl_loss(poss)
            regularizer=l2_reg_loss(cfg['reg'],users,items)
            return main+contrast+regularizer,dict(mainLoss=main,selfContrast=contrast,regLoss=regularizer)
        if self.name=='lightgcn':
            main,penalty=self.core.bpr_loss(ancs,poss,negs)
            penalty=penalty*cfg['reg']
            return main+penalty,dict(mainLoss=main,regLoss=penalty)
        if self.name=='biasmf':
            return self.core.loss(ancs,poss,negs,cfg['reg'])
        if self.name=='neumf':
            return self.core.loss(ancs,poss,negs,self.train_matrix,cfg['reg'])
        if self.name in ['ngcf','gccf','autorec','gcmc','dgcf','stgcn','pinsage']:
            return self.core.loss(ancs,poss,negs,cfg['reg'])
        if self.name=='hccf':
            self.core._stable_temperature=cfg['baseline_temp']
            main,contrast=self.core.calcLosses(ancs,poss,negs,self.graph,1-cfg['baseline_dropout'])
            regularizer=calcRegLoss(self.core)*cfg['reg']
            contrast=contrast*cfg['baseline_ssl']
            return main+contrast+regularizer,dict(mainLoss=main,selfContrast=contrast,regLoss=regularizer)
        if self.name=='ncl':
            main,structure,prototype=self.core.calculate_loss(dict(user_id=ancs,item_id=poss,neg_item_id=negs))
            return main+structure+prototype,dict(mainLoss=main,selfContrast=structure,contrastDistill=prototype)
        users,items=self.core._forward_gcn(self.graph)
        a,b=self.core._forward_gcn(self.views[0]);c,d=self.core._forward_gcn(self.views[1])
        a,b,c,d=[F.normalize(value,dim=1) for value in [a,b,c,d]]
        score=(users[ancs]*items[poss]).sum(-1)-(users[ancs]*items[negs]).sum(-1)
        main=-F.logsigmoid(score).sum()
        regularizer=.5*cfg['reg']*(self.uEmbeds[ancs].square().sum()+self.iEmbeds[poss].square().sum()+self.iEmbeds[negs].square().sum())
        contrast=0
        for anchor,candidate,ids in [(a,c,ancs),(b,d,poss)]:
            selected=anchor[ids]
            positive=(selected*candidate[ids]).sum(-1)/cfg['baseline_temp']
            contrast=contrast+(row_logsumexp(selected,candidate,cfg['baseline_temp'],args.candidate_chunk)-positive).sum()
        contrast=contrast*cfg['baseline_ssl']
        return main+regularizer+contrast,dict(mainLoss=main,selfContrast=contrast,regLoss=regularizer)

    def __getstate__(self):
        state=super().__getstate__()
        state.pop('views',None)
        return state

    def clip_gradients(self):
        if self.name=='stgcn':
            return self.core.clip_gradients()
