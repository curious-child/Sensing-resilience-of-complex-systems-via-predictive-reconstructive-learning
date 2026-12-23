"""PRISM losses, latent manifold indicators and coverage, Figs. 3–6, S1 and S3–S10."""
import copy
import random
import numpy as np
import torch
from torch_geometric.data import Data
from .cache import DATA, WEIGHTS, RUN, SEED, SIS_VARIANTS, LORA_RANK, LORA_SCALE, read
from .encoder import (PathData, path_keys, load_model, load_encoders, encoder_readout,
                      embedding_indicators, constant_prediction, decompose_representation_variance, inference_device)
from .original_sampling_protocol import (
    evaluate_original, replay_original_negative_sampling, sample_trajectory_ids, seed_original,
)
from .simulation import series
from . import scoring
from models.neuronal_reconstruction import reconstruction_from_probabilities


def measurements(model, graph, sigma, scratch, dynamic, role, device, negatives, loss_model=None):
    capture = []
    def decoded(module, inputs, probabilities):
        capture.append((inputs[0].shape[0], inputs[1], probabilities))

    with torch.inference_mode():
        readout = model if loss_model is None else loss_model
        handle = readout.edge_decoder.register_forward_hook(decoded) if dynamic == 'Neuronal' else None
        try:
            raw = evaluate_original(readout, graph, capture_encoder=loss_model is None, allow_empty_edges=True)
        finally:
            if handle is not None:
                handle.remove()
        loss = None
        if graph.edge_index.numel():
            loss = float(raw['reconstruction_loss'])
            if dynamic == 'Neuronal':
                (n, indices, probabilities), = capture
                loss = float(reconstruction_from_probabilities(
                    n_nodes=n, edge_index=graph.edge_index, negative_edge_index=negatives,
                    pair_index=indices, probabilities=probabilities, degree_loss_weight=readout.degree_loss_weight))
        n = graph.num_nodes
        if loss_model is None:
            h = raw['encoder_output'].reshape(n, 5, 10, 128)
            u, b = raw['trajectory_embeddings'], raw['node_embedding'].cpu().numpy()
        else:
            # The original loss was measured before merging LoRA. The indicator run used the merged weights.
            x = graph.x[..., 0].cpu().numpy().transpose(1, 2, 0)
            h, u, b, _ = encoder_readout(model, x, device)
        stats, sigma = embedding_indicators(h, u, b, sigma, scratch, device, dynamic, role, dense_sis=True)
    return [float(raw['prediction_loss']), loss, *stats], sigma


def tuning_models(dynamic,family,device):
    models={'joint':load_model(dynamic,'joint',device)}
    for role,stem in [('mixed60','mixed_60'),('mixed240','mixed_240'),('special60',family+'_60')]:
        models[role]=load_model(dynamic,'finetuning/'+stem,device)
    if dynamic=='Neuronal':
        from models.lora import attach
        model=copy.deepcopy(models['joint'])
        attach(model, LORA_RANK, LORA_SCALE)
        delta=torch.load(WEIGHTS/dynamic/'finetuning/mixed_240_lora.pt',map_location='cpu',weights_only=True)
        model.load_state_dict({**model.state_dict(),**delta},strict=True)
        models['mixed240_loss']=model.eval().requires_grad_(False)
    return models


def losses(path,device,limit=None):
    dynamic=path.dynamic
    models=tuning_models(dynamic,path.family,device)
    roles=('joint','special60','mixed60','mixed240')
    # S1 varies the training settings. Evaluate all checkpoints with the same loss.
    variants=()
    if dynamic=='SIS' and path.attack=='random':
        variants=SIS_VARIANTS
        for stem in variants:
            models[stem]=load_model(dynamic,'parameter_comparison/'+stem,device)
        roles+=variants
    # Match the devices used for the original neuronal ER targeted-removal experiment.
    cpu_rows={'mixed60':range(25),'special60':range(92,105)} if (
        dynamic,path.family,path.attack)==('Neuronal','ER','degree') else {}
    cpu_models={r:copy.deepcopy(models[r]).cpu() for r in cpu_rows if device!='cpu'}
    for model in cpu_models.values():
        model.device='cpu'
    seed_original(SEED)
    sigma=dict.fromkeys(roles)
    out={r:[] for r in roles}
    for j,n in enumerate(path.n[:limit]):
        matrix=path.graph(j)
        edge=torch.from_numpy(np.asarray(np.nonzero(matrix.toarray()),dtype=np.int64)).long()
        if dynamic=='SIS':
            sample_trajectory_ids(16,5)
        rng=random.getstate()
        negatives=replay_original_negative_sampling(models['joint'],edge)
        data=series(path,j,matrix)
        if data.shape!=(5,20,n):
            raise ValueError('Invalid prediction inputs')
        tensor=torch.from_numpy(data.transpose(2,0,1).copy()).unsqueeze(-1)
        graph=Data(x=tensor[:,:,:10],y=tensor[:,:,10:],edge_index=edge,num_nodes=int(n))
        for role in roles:
            random.setstate(rng)
            cpu=role in cpu_models and j in cpu_rows[role]
            run_device='cpu' if cpu else device
            model=cpu_models[role] if cpu else models[role]
            if role in variants:
                raw=evaluate_original(model,graph.to(run_device),allow_empty_edges=True)
                out[role].append([float(raw['prediction_loss']),float(raw['reconstruction_loss'])])
                continue
            loss_model=models.get('mixed240_loss') if role=='mixed240' else None
            values,sigma[role]=measurements(model,graph.to(run_device),sigma[role],None,dynamic,
                                             role,run_device,negatives,loss_model)
            out[role].append(values)
    return {r:np.asarray(v,dtype=float) for r,v in out.items()}


def indicators(path,models,device,decompose=False,limit=None):
    dynamic=path.dynamic
    sigmas=dict.fromkeys(models)
    out={r:[] for r in models}
    variance={}
    constant={}
    for j in range(len(path.n[:limit])):
        x=path.x(j)
        for role,model in models.items():
            if RUN=='published' and dynamic=='SIS' and role=='prediction':
                values=constant_prediction(model,x,constant)
            else:
                h,u,b,_=encoder_readout(model,x,device)
                values,sigmas[role]=embedding_indicators(h,u,b,sigmas[role],None,device,dynamic,role)
                if decompose:
                    a=decompose_representation_variance(u)
                    name='multitask' if role=='joint' else role
                    variance.setdefault(name,[]).append([a[k] for k in ('total','node','trajectory','interaction','coordinate')])
            out[role].append(values)
    return {r:np.array(v,float) for r,v in out.items()},variance


def coverage(dynamic,device,models):
    keys=path_keys(dynamic,300)
    guide=read(DATA/dynamic/'critical_points.npz')
    baselines=read(DATA/dynamic/'baseline_measurements.npz')
    counts=np.zeros((2,9,2),dtype=np.int16)
    distances=np.full((len(keys),len(scoring.models),len(scoring.labels),len(scoring.thresholds)),-1,dtype=np.int16)
    for i,key in enumerate(keys):
        path=PathData(key)
        print('Scoring',key,flush=True)
        table,_=indicators(path,models,device)
        label=int(guide['discontinuous'][i])
        kind=('continuous','discontinuous')[label]
        name=path.attack+'/'+str(path.index)
        lookup={v:j for j,v in enumerate(path.removed)}
        events=[(lookup[l],lookup[h]) for l,h in guide[name]]
        for m,role in enumerate(scoring.models):
            rows=scoring.score_path(key,kind,role,table[role],path.q,path.n,events)
            for row in rows:
                column=scoring.labels.index(row['metric'])
                for gate,threshold in enumerate(scoring.thresholds):
                    v=row[f"d{round(threshold*100)}"]
                    cur=distances[i,m,column,gate]
                    if np.isfinite(v) and (cur<0 or v<cur):
                        distances[i,m,column,gate]=int(v)
        for m,y in enumerate(baselines[name].T):
            groups=[(path.q[a],path.q[b]) for a,b in events]
            counts[label,m]+=scoring.score(path.q,path.removed,y,groups,True,dynamic)
    return dict(distance=distances,baselines=counts)


def compute(name,dynamic):
    device=inference_device()
    if name=='path_coverage':
        return coverage(dynamic,device,load_encoders(dynamic,device,True))
    if name=='training_objectives':
        models=load_encoders(dynamic,device)
    elif name=='baseline_indicators':
        models={'joint':load_model(dynamic,'joint',device)}
    result={}
    for key in path_keys(dynamic,1000):
        print('Computing',key,flush=True)
        path=PathData(key)
        prefix=path.attack+'/'+path.family
        if name=='training_comparison':
            values=losses(path,device)
        else:
            decompose=name=='training_objectives' and dynamic=='SIS' and path.attack=='random'
            values,variance=indicators(path,models,device,decompose)
            if name=='baseline_indicators':
                raw=values['joint']
                result[prefix]=raw/raw[0]
                continue
            for r,v in variance.items():
                result['variance/'+path.family+'/'+r]=np.asarray(v)
        for r,v in values.items():
            result[prefix+'/'+r]=v
    return result
