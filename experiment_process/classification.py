"""Frozen classifiers, KNN and t-SNE. The same graph ordering applies to all methods."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool, global_max_pool
from .cache import (DATA, WEIGHTS, RATIOS, read, BATCH_SIZE, TRIALS, SIS_MLP,
                    FEATURES, KNN, TSNE_OPTIONS)
from .encoder import inference_device, load_model, decompose_representation_variance
from . import resinf


def graph_set(dynamic,split,task,resinf_slots=False):
    """Use graph-local directed edge indices and the five recorded trajectories per sample."""
    root=DATA/dynamic
    name='supervised_'+split
    z=read(root/(name+'.npz'))
    positions=z[task+'_idx']
    slots=z[task+('_resinf' if dynamic=='Neuronal' and resinf_slots else '')+'_slots']
    labels=z[task+'_y']
    offsets=np.r_[0,z['edge_counts'].cumsum()]
    samples=[None]*len(labels)
    for part,(begin,end) in enumerate(z['parts'],1):
        with np.load(root/f'{name}_{part:02d}.npz') as raw:
            block=raw['x']
        bounds=np.r_[0,(z['n'][begin:end]*z['widths'][begin:end]*10).cumsum()]
        assert bounds[-1]==len(block)
        for i in np.flatnonzero((positions>=begin)&(positions<end)):
            gid=positions[i]
            j=gid-begin
            n=int(z['n'][gid])
            x=block[bounds[j]:bounds[j+1]].reshape(-1,10,n)[slots[i]]
            edges=z['edges'][:,offsets[gid]:offsets[gid+1]]
            samples[i]=Data(x=torch.from_numpy(x.transpose(2,0,1).copy()).unsqueeze(-1),
                            edge_index=torch.from_numpy(edges.astype('i8')),y=int(labels[i]),num_nodes=n)
    if any(g is None for g in samples):
        raise ValueError('Incomplete graph data')
    return samples,labels,z


def bank(dynamic,task,method):
    location=WEIGHTS/dynamic/'classification'/f'{task}_{method}.pt'
    return torch.load(location,map_location='cpu',weights_only=True)


def mlp_model(dynamic,classes,device):
    role=SIS_MLP if dynamic=='SIS' else 'joint'
    return Classifier(load_model(dynamic,role,device),classes).to(device).eval()


def load_head(model,state):
    missing,extra=model.load_state_dict(state,strict=False)
    if extra or any(not k.startswith('encoder.') for k in missing):
        raise ValueError('Wrong classifier architecture')
    return model


class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Linear(dim, 1)

    def forward(self, values, batch=None):
        # Preserve the supplied training script, including its dim=1 softmax.
        weighted = F.softmax(self.attention(values), dim=1) * values
        return global_mean_pool(weighted, batch) if batch is not None else weighted.mean(0, keepdim=True)


class Classifier(nn.Module):
    def __init__(self, encoder, classes):
        super().__init__()
        self.encoder, self.classes = encoder, classes
        self.encoder.requires_grad_(False)
        dim = encoder.get_representation_dim()
        self.pool = AttentionPool(dim)
        layers = []
        for hidden in (128, 64, 32):
            layers.extend([nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(.1)])
            dim = hidden
        self.body = nn.Sequential(*layers)
        self.output = nn.Linear(dim, 1 if classes == 2 else classes)
        self.scale = nn.Parameter(torch.randn(1) * .01)
        self.bias = nn.Parameter(torch.zeros(1))

    def classify(self, z, batch=None):
        logits = self.output(self.body(self.pool(z, batch)))
        return torch.sigmoid(self.scale * logits + self.bias) if self.classes == 2 else logits

    def forward(self, graph):
        with torch.no_grad():
            z = self.encoder.get_zlatent(graph)
        return self.classify(z, getattr(graph, "batch", None))


@torch.inference_mode()
def extract_features(encoder, dataset, stats, device):
    vectors = []
    encoder.eval()
    for graph in DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False):
        graph = graph.to(device)
        z = encoder.get_zlatent(graph)
        parts = []
        for name in stats:
            mean = global_mean_pool(z, graph.batch)
            if name == "std":
                variance = global_mean_pool((z-mean[graph.batch])**2, graph.batch)
                counts = torch.bincount(graph.batch).to(z.dtype)
                variance *= torch.where(counts>1, counts/(counts-1), 1).unsqueeze(1)
                parts.append(torch.sqrt(variance+1e-8))
            elif name == "mean":
                parts.append(mean)
            elif name == "max":
                parts.append(global_max_pool(z, graph.batch))
            elif name == "min":
                parts.append(-global_max_pool(-z, graph.batch))
            else:
                raise ValueError(name)
        vectors.append(torch.cat(parts, 1).cpu().numpy())
    return np.concatenate(vectors)


def _statistical_pool(node_features, batch_index):
    """Graph mean and unbiased standard deviation copied from KNN scripts."""
    import torch
    import torch_geometric.nn as pyg_nn

    mean = pyg_nn.global_mean_pool(node_features, batch_index)
    expanded = mean[batch_index]
    variance = pyg_nn.global_mean_pool(
        (node_features - expanded).pow(2), batch_index
    )
    graph_count = int(batch_index.max().item()) + 1
    for graph_index in range(graph_count):
        count = int((batch_index == graph_index).sum().item())
        if count > 1:
            variance[graph_index] = variance[graph_index] * count / (count - 1)
    standard_deviation = torch.sqrt(variance + 1e-8)
    return torch.cat((mean, standard_deviation), dim=1)

def tensor(x, device=None):
    import torch
    y = torch.as_tensor(x, dtype=torch.float64, device=device)
    if not bool(torch.isfinite(y).all()):
        raise ValueError('Nonfinite embedding')
    return y


def kernel(x, y, sigma):
    import torch
    if not math.isfinite(float(sigma)) or sigma <= 0:
        raise ValueError('Unavailable positive initial bandwidth')
    # cdist direct Euclidean mode avoids cancellation for near-identical points.
    d = torch.cdist(x, y, p=2, compute_mode='donot_use_mm_for_euclid_dist')
    return torch.exp(-d.square() / (2 * sigma * sigma))


def nonnegative(value, tolerance=1e-12):
    import torch
    if not bool(torch.isfinite(value).all()):
        raise ValueError('Nonfinite MMD arithmetic')
    if bool((value < -tolerance).any()):
        raise ArithmeticError('Negative squared MMD beyond roundoff tolerance')
    return value.clamp_min(0)


def kernel_sums(x, y, sigma, block=256):
    import torch
    x, y = tensor(x), tensor(y)
    if not len(x) or not len(y):
        raise ValueError('Empty distributions are unavailable')
    rows = torch.zeros(len(x), dtype=torch.float64, device=x.device)
    for i in range(0, len(x), block):
        for j in range(0, len(y), block):
            rows[i:i+block] += kernel(x[i:i+block], y[j:j+block], sigma).sum(1)
    return rows


def mmd2(x, y, sigma, block=256):
    x, y = tensor(x), tensor(y)
    if x.shape == y.shape and bool((x == y).all()):
        return 0.0
    a = kernel_sums(x, x, sigma, block).sum() / len(x)**2
    b = kernel_sums(y, y, sigma, block).sum() / len(y)**2
    c = kernel_sums(x, y, sigma, block).sum() / (len(x)*len(y))
    return float(nonnegative(a+b-2*c))


def readout(model, graphs):
    import torch

    device = next(model.parameters()).device
    lengths = [len(graph.x) for graph in graphs]
    flat = torch.cat([graph.x for graph in graphs]).to(device).reshape(-1, 10, 1)
    decoder = torch.cat((flat[:, -model.label_len:], flat.new_zeros((len(flat), model.pred_len, 1))), 1)
    captured = []
    hook = model.cond_pred_model.node_enc_reduc.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach()))
    try:
        with torch.inference_mode():
            u = model.cond_pred_model.Z_latent(flat, decoder).reshape(-1, 5, 128)
            b = model.traj_reduc(u)
            h = captured[0].reshape(-1, 5, 10, 128)
            result = []
            for hu, uu, bb in zip(h.split(lengths), u.split(lengths), b.split(lengths)):
                initial = hu[:, :, 0].reshape(-1, 128).double()
                pair = torch.pdist(initial)
                pair = pair[pair > 0].cpu().numpy()
                sigma = float(np.median(pair)) if len(pair) else np.nan
                first_last = (sum(mmd2(hu[:, r, 0], hu[:, r, 9], sigma)**0.5
                                  for r in range(5))/5 if np.isfinite(sigma) else np.nan)
                coordinate = decompose_representation_variance(uu.cpu().numpy())['coordinate']
                dist = torch.pdist(bb)
                pooled = torch.cat((bb.mean(0), (bb.var(0, unbiased=True)+1e-8).sqrt()))
                result.append((pooled.cpu().numpy(), [first_last, coordinate, float(dist.mean())], sigma))
            return result
    finally:
        hook.remove()


def heuristics(model,graphs):
    rows=[]
    for i in range(0,len(graphs),BATCH_SIZE):
        rows.extend(row[1] for row in readout(model,graphs[i:i+BATCH_SIZE]))
    return np.asarray(rows)


def knn_scores(train,test,labels,truth,metadata,task):
    scores=np.zeros((len(RATIOS),TRIALS))
    for i in range(len(RATIOS)):
        for trial,draw in enumerate(metadata[f'{task}_draw_{i}']):
            clf=KNeighborsClassifier(**KNN,n_jobs=1)
            clf.fit(train[draw],labels[draw])
            scores[i,trial]=f1_score(truth,clf.predict(test),average='weighted')
    return scores


def projection(dynamic,device):
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits
    import inspect
    task='binary' if dynamic=='SIS' else 'three_class'
    graphs,_,_=graph_set(dynamic,'train',task)
    model=load_model(dynamic,'joint',device)
    frames=read(DATA/dynamic/'projection_frame.npz')
    vectors=[]
    with torch.inference_mode():
        for batch in DataLoader(graphs,batch_size=BATCH_SIZE,shuffle=False):
            batch=batch.to(device)
            vectors.append(_statistical_pool(model.get_zlatent(batch),batch.batch).cpu().numpy())
    options = TSNE_OPTIONS.copy()
    if 'max_iter' not in inspect.signature(TSNE).parameters:
        options['n_iter'] = options.pop('max_iter')
    with threadpool_limits(limits=2):
        points=TSNE(n_components=2,perplexity=int(frames['perplexity']),**options).fit_transform(np.concatenate(vectors))
    return {'coordinates':(points.astype('f8')-frames['origin'])@frames['rotation']+frames['center']}


def classify(dynamic,task,device):
    classes=2 if task=='binary' else 3
    stats=FEATURES[dynamic]
    train,y,meta=graph_set(dynamic,'train',task)
    test,truth,labels=graph_set(dynamic,'test',task)
    results={'gbb':f1_score(truth,labels[task+'_gbb'],average='weighted')}
    short=dynamic=='Neuronal' and task=='binary'
    for role in (['joint'] if short else ['joint','prediction','reconstruction','untrained']):
        encoder=load_model(dynamic,role,device)
        vectors=[extract_features(encoder,graphs,stats,device) for graphs in (train,test)]
        results['knn' if role=='joint' else role]=knn_scores(*vectors,y,truth,meta,task)
        if role=='joint' and not short:
            results['heuristics']=knn_scores(heuristics(encoder,train),heuristics(encoder,test),y,truth,meta,task)
    # Frozen encoder outputs are shared by the 100 classifier heads.
    mlp=mlp_model(dynamic,classes,device)
    with torch.inference_mode():
        batches=[]
        for batch in DataLoader(test,batch_size=BATCH_SIZE,shuffle=False):
            batch=batch.to(device)
            batches.append((mlp.encoder.get_zlatent(batch),batch.batch))
        heads=bank(dynamic,task,'mlp')
        reference=bank(dynamic,task,'resinf')
        other=resinf.build_model(classes).to(device).eval()
        original,check,_=graph_set(dynamic,'test',task,resinf_slots=True)
        np.testing.assert_array_equal(check,truth)
        for name in ('mlp','resinf'):
            results[name]=np.empty((len(RATIOS),TRIALS))
        for i,ratio in enumerate(RATIOS):
            print(dynamic,task,ratio,flush=True)
            for trial in range(TRIALS):
                key=f'{ratio:.3f}/{trial}'
                load_head(mlp,heads[key])
                values=torch.cat([mlp.classify(z,b) for z,b in batches])
                pred=(values.reshape(-1)>.5).long() if classes==2 else values.argmax(-1)
                results['mlp'][i,trial]=f1_score(truth,pred.cpu().numpy(),average='weighted')
                other.load_state_dict(reference[key])
                outputs=resinf.predict(other,original,classes,device)
                results['resinf'][i,trial]=f1_score(truth,outputs,average='weighted')
    if short:
        for method in ('mlp','resinf','knn'):
            x=results[method]
            results[method]=np.column_stack((x.min(1),x.mean(1),x.max(1)))
    return {task+'/'+k:v for k,v in results.items()}


def compute(name,dynamic):
    device=inference_device()
    if name=='representation_tsne':
        return projection(dynamic,device)
    out=classify(dynamic,'binary',device)
    if dynamic=='Neuronal':
        out.update(classify(dynamic,'three_class',device))
    return out
