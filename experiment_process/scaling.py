"""Fig. S13. Reaggregate the original hardware measurements at each system size."""
import numpy as np
from sklearn.metrics import f1_score
from .cache import DATA, read, SCALE_FAMILIES, SCALE_METHODS, SAMPLES_PER_FAMILY, KNN


def compute(name,dynamic):
    import pandas as pd
    measured=read(DATA/dynamic/'benchmark.npz')
    rows=[]
    with np.load(DATA/dynamic/'scaling.npz') as raw:
        for n in sorted({int(k.split('/')[0]) for k in measured}):
            samples=[f'{family}_N{n}/{i}/' for family in SCALE_FAMILIES for i in range(SAMPLES_PER_FAMILY)]
            y=[int(raw[key+'y']) for key in samples]
            for method in SCALE_METHODS:
                prefix=f'{n}/{method}/'
                trials=measured[prefix+'prediction']
                if method=='gbb':
                    expected=[]
                    for key in samples:
                        delta,rate=raw[key+'params']
                        k=np.bincount(raw[key+'edge'][0].astype(int),minlength=n).astype(float)
                        expected.append(int(rate*(k@k)>delta*k.sum()))
                    np.testing.assert_array_equal(expected,trials[0])
                scores=[f1_score(y,pred,average='weighted',zero_division=0) for pred in trials]
                values={'time_ms':np.median(measured[prefix+'time_ms'],axis=1),'f1_weighted':scores}
                for field in ('cpu_peak_rss_sampled_bytes','gpu_peak_allocated_bytes'):
                    if prefix+field in measured:
                        values[field]=measured[prefix+field]
                row={'n':n,'method':method}
                for field,totals in values.items():
                    if len(totals)!=len(trials):
                        raise ValueError('Incomplete measurement for '+prefix)
                    row[field+'_mean']=np.mean(totals)
                    row[field+'_std']=np.std(totals)
                rows.append(row)
    table=pd.DataFrame(rows)
    return {k:table[k].to_numpy(dtype=str if k=='method' else None) for k in table}


def replay_predictions(size, trial, sample_count=20):
    """Repeat classification on ER then SF. Historical time and memory are never overwritten."""
    import torch
    from sklearn.neighbors import KNeighborsClassifier
    from .classification import (bank,graph_set,extract_features,load_head,mlp_model,
                                 load_model,inference_device,resinf)

    class SharedEncoder(torch.nn.Module):
        """Reuse trained modules only; neither decoder is retained or invoked."""
        def __init__(self, full):
            super().__init__()
            ns = full.cond_pred_model
            for name in ("enc_embedding", "encoder", "tau_learner", "delta_learner", "node_enc_reduc"):
                setattr(self, name, getattr(ns, name))
            self.traj_reduc = full.traj_reduc
            self.hidden_dim = full.hidden_dim
            self.windows = full.windows
    
        def get_zlatent(self, graph):
            return self.forward(graph.x)
    
        def forward(self, x):
            n, m, w, f = x.shape
            if w != self.windows or f != 1:
                raise ValueError("History shape does not match the trained encoder")
            raw = x.reshape(n * m, w, f)
            mean = raw.mean(1, keepdim=True)
            centered = raw - mean
            std = torch.sqrt(centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
            tau = self.tau_learner(raw, std).exp()
            delta = self.delta_learner(raw, mean)
            embedded = self.enc_embedding(x=centered / std, x_mark=None)
            encoded, _ = self.encoder(embedded, attn_mask=None, tau=tau, delta=delta)
            nodes = self.node_enc_reduc(encoded).reshape(n, m, self.hidden_dim)
            return self.traj_reduc(nodes)
    if not 1<=sample_count<=20:
        raise ValueError("Each size has 20 networks")
    device=inference_device()
    train,labels,metadata=graph_set('SIS','train','binary')
    sample=metadata['binary_draw_5'][trial]  # 10% labeled
    encoder=load_model('SIS','joint',device)
    vectors=extract_features(encoder,[train[i] for i in sample],('std',),device)
    knn=KNeighborsClassifier(**KNN)
    knn.fit(vectors.astype('f8'),labels[sample])
    key=f'0.100/{trial}'
    mlp=load_head(mlp_model('SIS',2,device),bank('SIS','binary','mlp')[key])
    reference=resinf.build_model(2).to(device).eval()
    reference.load_state_dict(bank('SIS','binary','resinf')[key])
    mlp.encoder=SharedEncoder(mlp.encoder).eval()
    encoder=SharedEncoder(encoder).eval()
    output={k:[] for k in SCALE_METHODS}
    with np.load(DATA/'SIS'/'scaling.npz') as raw, torch.inference_mode():
        for i in range(sample_count):
            family=SCALE_FAMILIES[i//SAMPLES_PER_FAMILY]
            name=f'{family}_N{size}/{i%SAMPLES_PER_FAMILY}/'
            x=raw[name+'x'].astype('f4')
            n=len(x)
            edges=raw[name+'edge'].astype('i8')
            k=np.bincount(edges[0],minlength=n).astype(float)
            delta,rate=raw[name+'params']
            output['gbb'].append(int(rate*(k@k)>delta*k.sum()))
            adjacency=np.zeros((n+1,n+1),dtype='f4')
            adjacency[edges[0],edges[1]]=1
            adjacency[-1,:n]=1
            rows,cols=adjacency.sum(1),adjacency.sum(0)
            left,right=np.zeros_like(rows),np.zeros_like(cols)
            np.power(rows,-.5,out=left,where=rows!=0)
            np.power(cols,-.5,out=right,where=cols!=0)
            adjacency*=left[:,None]
            adjacency*=right[None,:]
            t=x.transpose(1,0,2)
            t=torch.as_tensor(np.concatenate((t,t.mean(1,keepdims=True)),1),device=device)
            value=reference(t,torch.as_tensor(adjacency,device=device))
            output['resinf'].append(int(float(value.flatten()[0])>.5))
            del adjacency
            from torch_geometric.data import Data
            graph=Data(x=torch.as_tensor(x,device=device).unsqueeze(-1),num_nodes=n)
            z=encoder.get_zlatent(graph)
            v=((z-z.mean(0))**2).mean(0)*n/(n-1)
            output['knn'].append(int(knn.predict(torch.sqrt(v+1e-8)[None,:].cpu().numpy())[0]))
            y=mlp.classify(mlp.encoder.get_zlatent(graph))
            output['mlp'].append(int(float(y.flatten()[0])>.5))
    return output
