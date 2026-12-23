"""Five-snapshot classification and critical-point prediction on the published windows."""
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist
from .cache import DATA, ROLES, GROUPS, RUN, read, WINDOW, NEIGHBORS, TRIALS
from .encoder import inference_device, PathData, load_encoders, constant_prediction
from .simulation import fixed_observation

def graph_summary(b):
    """Graph-level pooling, mean + sqrt(unbiased variance + 1e-8)."""
    b=np.asarray(b)
    if b.ndim!=2 or b.shape[1]!=128 or len(b)<2 or not np.isfinite(b).all():raise ValueError('Invalid full-node B')
    v=b.astype(np.float64)
    return np.concatenate((v.mean(0),np.sqrt(v.var(0,ddof=1)+1e-8)))

def summaries(model, arrays, device):
    """Use the original temporal and trajectory pooling, including the batch layout."""
    import torch

    sizes = [a.shape[2] for a in arrays]
    values = np.concatenate(arrays, axis=2) if len(arrays) > 1 else arrays[0]
    flat = torch.as_tensor(values.transpose(2, 0, 1).copy(), dtype=torch.float32, device=device).reshape(-1, 10, 1)
    decoder = torch.cat((flat[:, -model.label_len:],
                         torch.zeros((len(flat), model.pred_len, 1), device=device)), dim=1)
    with torch.inference_mode():
        u = model.cond_pred_model.Z_latent(flat, decoder).reshape(sum(sizes), 5, 128)
        b = model.traj_reduc(u).cpu().numpy()
    return [graph_summary(v) for v in np.split(b, np.cumsum(sizes)[:-1], axis=0)]


class WindowEncoder:
    def __init__(self, dynamic, device):
        self.dynamic = dynamic
        self.device = device
        self.models = load_encoders(dynamic, device, include_finetuned=False)
        self.constant = {}
        self.constant_by_size = {}

    def single(self, role, x):
        import torch

        model = self.models[role]
        if (RUN, self.dynamic, role) != ('published', 'SIS', 'prediction'):
            return summaries(model, [x], self.device)[0]
        # The original SIS prediction-only run used the CPU, including subnormal values.
        constant_prediction(model, x, self.constant)
        n = x.shape[2]
        if 'vector' not in self.constant:
            return summaries(model, [x], 'cpu')[0]
        if n not in self.constant_by_size:
            v = torch.as_tensor(self.constant['vector'], dtype=torch.float32).reshape(1, 1, 128)
            with torch.inference_mode():
                b = model.traj_reduc(v.expand(n, 5, 128).contiguous()).cpu().numpy()
            self.constant_by_size[n] = graph_summary(b)
        return self.constant_by_size[n]

    def path_vectors(self, path, spec, moving, fixed):
        key = path.key
        indices = set(moving) | set(fixed)
        batches = spec.get('batched', [])
        batch_indices = {i for first, length in batches for i in range(first, first + length)}
        x = {i: path.x(i) for i in sorted(indices | batch_indices)}
        native = set(spec.get('native', ()))
        vectors = {role: {} for role in ROLES}
        for i in sorted(indices):
            for role in ROLES:
                if role == 'joint' and i in batch_indices and i not in native and i not in fixed:
                    continue
                vectors[role][i] = self.single(role, x[i])
        controls = {role: {} for role in ROLES}
        for i in sorted(fixed):
            matrix = path.graph(i)
            slots = path.slots[i]
            repeats = [fixed_observation(matrix, self.dynamic, key + f's{i}_{j}', slots) for j in range(1, WINDOW)]
            for role in ROLES:
                controls[role][i] = np.concatenate([vectors[role][i]] + [self.single(role, a) for a in repeats])
        for first, length in batches:
            idx = range(first, first + length)
            pooled = summaries(self.models['joint'], [x[i] for i in idx], self.device)
            for i, v in zip(idx, pooled):
                if i in moving and i not in native:
                    vectors['joint'][i] = v
        return vectors, controls

def neighbor_weights(distances, counts, order):
    cutoff = distances[order[np.searchsorted(np.cumsum(counts[order]), NEIGHBORS)]]
    take = (counts > 0) & (distances <= cutoff)
    if np.any(take & (distances == 0)):
        take &= distances == 0
        return take, counts[take]
    return take, counts[take] / distances[take]


def predict(windows, references, counts, labels, remaining, *, regression):
    votes = np.empty((len(counts), len(windows), 4))
    forecasts = np.empty((len(counts), len(windows))) if regression else None
    moving = labels != 3
    counts_moving = counts[:, moving]
    for first in range(0, len(windows), 32):
        batch = cdist(windows[first:first + 32], references)
        for j, distances in enumerate(batch, start=first):
            order = np.argsort(distances)
            if regression:
                moving_distances = distances[moving]
                moving_order = np.argsort(moving_distances)
            for trial, draw in enumerate(counts):
                take, weight = neighbor_weights(distances, draw, order)
                v = np.bincount(labels[take], weights=weight, minlength=4)
                votes[trial, j] = v / v.sum()
                if regression:
                    take, weight = neighbor_weights(moving_distances, counts_moving[trial], moving_order)
                    forecasts[trial, j] = np.average(remaining[take], weights=weight)
    return votes, forecasts


def add_to_confusion(cm, truth, probabilities):
    for matrix, classes in zip(cm, probabilities.argmax(axis=2)):
        matrix[truth] += np.bincount(classes, minlength=4)


def settings(m,i):
    batches=m['batched']
    native=m['native']
    return {'batched':batches[batches[:,0]==i,1:].astype(int).tolist(),
            'native':native[native[:,0]==i,1].astype(int).tolist()}


def training_vectors(m,encoder):
    rows=m['train']
    references={r:np.empty((len(rows),WINDOW*256),dtype=np.float64) for r in ROLES}
    for i in np.unique(rows[:,0]):
        if m['split'][i]!='train':
            raise ValueError('Invalid training partition')
        ids=np.flatnonzero(rows[:,0]==i)
        x=rows[ids]
        moving=set(x[x[:,2]!=3,4:].ravel().tolist())
        fixed=set(x[x[:,2]==3,1].tolist())
        path=PathData(m['paths'][i])
        vectors,controls=encoder.path_vectors(path,settings(m,i),moving,fixed)
        for pos in ids:
            row=rows[pos]
            for role in ROLES:
                references[role][pos]=(controls[role][row[1]] if row[2]==3 else
                                        np.concatenate([vectors[role][j] for j in row[4:]]))
    return references


def compute(name,dynamic):
    m=read(DATA/dynamic/'transition_windows.npz')
    encoder=WindowEncoder(dynamic,inference_device())
    counts=m['draws'].astype(int)
    labels=m['train'][:,2].astype(int)
    remaining=m['train'][labels!=3,3].astype(int)
    if counts.shape!=(TRIALS,len(labels)) or np.any(counts<0):
        raise ValueError('Missing training draws')
    refs=training_vectors(m,encoder)
    matrices=np.zeros((len(ROLES),TRIALS,4,4),dtype=np.int32)
    errors=defaultdict(list)
    out={}
    for i in np.flatnonzero(m['split']!='train'):
        path=PathData(m['paths'][i])
        boundary=int(m['boundary'][i])
        label=int(m['label'][i])
        ends=np.flatnonzero(path.removed<boundary)[WINDOW-1:]
        positions=path.removed[ends]
        fixed=m['fixed'][m['fixed'][:,0]==i,1].tolist()
        moving=range(ends[-1]+1) if len(ends) else ()
        vectors,controls=encoder.path_vectors(path,settings(m,i),moving,fixed)
        for rid,role in enumerate(ROLES):
            if fixed:
                x=np.asarray([controls[role][j] for j in fixed])
                prob,_=predict(x,refs[role],counts,labels,remaining,regression=False)
                add_to_confusion(matrices[rid],3,prob)
            if not len(ends):
                continue
            x=np.array([np.concatenate([vectors[role][j] for j in range(k-WINDOW+1,k+1)]) for k in ends])
            prob,forecast=predict(x,refs[role],counts,labels,remaining,regression=True)
            add_to_confusion(matrices[rid],label,prob)
            error=np.abs(forecast-(boundary-positions)).mean(axis=1)
            pair=np.stack([error,100*error/boundary],axis=-1)
            errors[rid,('discontinuous','random','degree')[label]].append(pair)
            if label!=0:
                errors[rid,'continuous'].append(pair)
            if role=='joint':
                for letter in ('a','c'):
                    for j,k in enumerate(m[letter]):
                        if k!=i:
                            continue
                        field=letter+str(j)
                        shown=m[field+'_removed']
                        ids=np.searchsorted(positions,shown)
                        np.testing.assert_array_equal(positions[ids],shown)
                        out[field]=prob.mean(0)[ids] if letter=='a' else forecast[:,ids]
    out['confusions']=matrices
    out['mae']=np.asarray([[np.mean(errors[rid,g],axis=0).mean(axis=0) for g in GROUPS] for rid in range(len(ROLES))])
    return out
