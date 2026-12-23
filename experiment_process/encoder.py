"""Shared graph reader and frozen PRISM inference."""
import math
import numpy as np
import torch
from scipy import sparse
from scipy.spatial.distance import pdist
from .cache import DATA, WEIGHTS, ROLES, RUN, model_config
from models.pred_model.AE_recon_model import AE_recon_model


def inference_device():
    torch.set_num_threads(2)
    torch.set_flush_denormal(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model(dynamic, role, device):
    net=model_config(dynamic,role)
    if net['model_task'] != 'AE_recon':
        raise ValueError('Expected the dual-task autoencoder')
    net['device']=net['Dy_transformer']['device']=device
    model=AE_recon_model(net).to(device)
    path=WEIGHTS/dynamic/(role+'.pt')
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    if dynamic=='Neuronal' and role=='prediction':
        install_attention_overflow_recovery(model)
    return model.eval().requires_grad_(False)


def load_encoders(dynamic,device,include_finetuned=False):
    models={r:load_model(dynamic,r,'cpu' if (RUN,dynamic,r)==('published','SIS','prediction') else device) for r in ROLES}
    if include_finetuned:
        for size in (60,240):
            models['mixed'+str(size)]=load_model(dynamic,'finetuning/mixed_'+str(size),device)
    return models


class PathData:
    """Load a single path, preserving the node and trajectory order in every snapshot."""
    def __init__(self, key):
        self.key=key
        self.dynamic,size,network,self.attack,_=key.split('/')
        self.family=network.split('__')[0]
        prefix=f'perturbation_{size}_{self.attack}'
        root=DATA/self.dynamic
        with np.load(root/(prefix+'.npz')) as z:
            self.index=list(z['paths']).index(key)
            tag='p'+str(self.index)
            for k in ('n','q','states','slots','graphs','degree','neighbors','parts'):
                setattr(self,k,z[tag+'_'+k])
        self.n=self.n.astype(int)
        self.offset=np.r_[0,np.cumsum(self.n)]
        self.removed=self.n[0]-self.n
        self.graph_offset=np.r_[0,np.cumsum(self.n[self.graphs])]
        self.indptr=np.r_[0,np.cumsum(self.degree,dtype=np.int64)]
        blocks=[]
        for begin,end,part in self.parts:
            with np.load(root/f'{prefix}_{part:02d}.npz') as z:
                block=z[tag]
                assert block.shape[2]==self.offset[end]-self.offset[begin]
                blocks.append(block)
        self.data=blocks[0] if len(blocks)==1 else np.concatenate(blocks,axis=2)
        if self.data.shape[2]!=self.offset[-1]:
            raise ValueError('Missing observations for '+key)

    def x(self,j,steps=10):
        return np.ascontiguousarray(self.data[:,:steps,self.offset[j]:self.offset[j+1]])

    def graph(self,j):
        i,=np.flatnonzero(self.graphs==j)
        left,right=self.graph_offset[i:i+2]
        ptr=self.indptr[left:right+1]
        col=self.neighbors[ptr[0]:ptr[-1]].astype(np.int32)
        return sparse.csr_matrix((np.ones(len(col),dtype='f4'),col,ptr-ptr[0]),shape=(self.n[j],)*2)


def path_keys(dynamic,size):
    paths=[]
    for attack in ('degree','random'):
        with np.load(DATA/dynamic/f'perturbation_{size}_{attack}.npz') as z:
            paths.extend(z['paths'].tolist())
    return sorted(paths)


def bandwidth(x,scratch=None):
    distances=torch.pdist(x.double()).cpu().numpy()
    positive=distances[distances>0]
    return float(np.median(positive)) if positive.size else None


def encoder_readout(model,x,device):
    """Only Z_latent and pooling: no y, predictor, decoder or negative sampling."""
    import numpy as np
    import torch
    x=np.asarray(x)
    if x.ndim!=3 or x.shape[:2]!=(5,10) or not np.isfinite(x).all():
        raise ValueError('Frozen readout requires finite [5,10,N]')
    n=x.shape[2];pool=model.cond_pred_model.node_enc_reduc;captured={}
    hooks=[pool.register_forward_pre_hook(lambda m,args:captured.update(H=args[0].detach())),
           pool.register_forward_hook(lambda m,args,out:captured.update(U=out.detach())),
           pool.attention.register_forward_hook(lambda m,args,out:captured.update(scores=out.detach()))]
    values=torch.as_tensor(x.transpose(2,0,1).copy(),dtype=torch.float32,device=device).unsqueeze(-1)
    flat=values.reshape(n*5,10,1)
    decoder_shape=torch.cat((flat[:,-model.label_len:],torch.zeros((n*5,model.pred_len,1),device=device)),dim=1)
    try:
        with torch.inference_mode():
            actual_u=model.cond_pred_model.Z_latent(flat,decoder_shape)
            if not torch.is_tensor(actual_u): raise ValueError('Unexpected conditional/variational encoder')
            u=actual_u.reshape(n,5,128);b=model.traj_reduc(u)
            h=captured['H'].reshape(n,5,10,128)
            weights=torch.softmax(captured['scores'],dim=1).reshape(n,5,10)
            if not torch.equal(actual_u,captured['U']): raise ValueError('Actual time pooling differs')
            if not all(torch.isfinite(v).all() for v in (h,u,b,weights)): raise ValueError('Nonfinite latent array')
            return tuple(v.cpu().numpy().copy() for v in (h,u,b,weights))
    finally:
        for hook in hooks: hook.remove()


def install_attention_overflow_recovery(model):
    """Frozen evaluation only: retain normal outputs; widen overflowing logits.

    The library implementation multiplies finite FP32 dot products by exp(tau)
    before softmax. Widening only this intermediate avoids inf/inf without
    clipping, changing parameters, or altering the attention equation. This is
    an instance-local adapter; the library, training and other models stay as-is.
    """
    import torch
    from torch_timeseries.nn.SelfAttention_Family import DSAttention, TriangularCausalMask

    for module in model.modules():
        if not isinstance(module, DSAttention):
            continue
        original = module.forward

        def forward(queries, keys, values, attn_mask, tau=None, delta=None,
                    _module=module, _original=original):
            if _module.training:
                raise RuntimeError('Attention overflow recovery is frozen-evaluation only')
            output = _original(queries, keys, values, attn_mask, tau=tau, delta=delta)
            if all(v is None or torch.isfinite(v).all() for v in output):
                return output
            operands = (queries, keys, values, tau, delta)
            if not all(v is None or torch.isfinite(v).all() for v in operands):
                raise ValueError('Nonfinite attention operand; precision recovery refused')
            b, length, _, width = queries.shape
            dot = torch.einsum('blhe,bshe->bhls', queries, keys)
            if not torch.isfinite(dot).all():
                raise ValueError('Nonfinite attention dot product; precision recovery refused')
            t = 1.0 if tau is None else tau.double().unsqueeze(1).unsqueeze(1)
            d = 0.0 if delta is None else delta.double().unsqueeze(1).unsqueeze(1)
            scores = dot.double() * t + d
            if not torch.isfinite(scores).all():
                raise ValueError('Nonfinite widened attention logits')
            if _module.mask_flag:
                if attn_mask is None:
                    attn_mask = TriangularCausalMask(b, length, device=queries.device)
                scores.masked_fill_(attn_mask.mask, -float('inf'))
            scale = _module.scale or 1.0 / math.sqrt(width)
            attention = torch.softmax(scale * scores, dim=-1).to(values.dtype)
            result = torch.einsum('bhls,bshd->blhd', attention, values).contiguous()
            if not torch.isfinite(result).all() or not torch.isfinite(attention).all():
                raise ValueError('Nonfinite attention after widened-logit recovery')
            return result, attention if _module.output_attention else None

        module.forward = forward
VARIANCE_COMPONENTS = ('node', 'trajectory', 'interaction', 'coordinate')


def decompose_representation_variance(values):
    """Balanced node x trajectory decomposition, within each coordinate.

    Population components are all multiplied by K/(K-1), so their sum is
    exactly the flattened sample variance used by the original model.
    This is a readout of U after temporal attention, before trajectory attention.
    """
    u = np.asarray(values, dtype=np.float64)
    if u.ndim != 3 or u.shape[0] < 1 or u.shape[1:] != (5, 128) or not np.isfinite(u).all():
        raise ValueError('Variance decomposition requires finite U[N,5,128]')
    a, b = u.mean(axis=1), u.mean(axis=0)
    c = b.mean(axis=0)
    mu = float(c.mean())
    factor = u.size/(u.size-1.)
    residuals = (a-c, b-c, u-a[:, None, :]-b[None, :, :]+c, c-mu)
    result = {key: float(np.mean(r*r)*factor)
              for key, r in zip(VARIANCE_COMPONENTS, residuals)}
    total = float(np.var(u, ddof=1))
    reconstructed = sum(result.values())
    if not np.isclose(reconstructed, total, rtol=1e-10, atol=1e-12):
        raise ValueError('Four variance components do not reconstruct total variance')
    result.update(total=total,mean=mu)
    return result

def certify(model, reference_rows):
    import numpy as np
    import torch

    from torch_timeseries.nn.Transformer_EncDec import Encoder,EncoderLayer
    assert not model.training and all(p.dtype==torch.float32 for p in model.parameters())
    net=model.cond_pred_model;enc=net.encoder
    assert type(enc) is Encoder and enc.conv_layers is None and len(enc.attn_layers)==4
    assert type(enc.norm) is torch.nn.LayerNorm and enc.norm.normalized_shape==(128,) and enc.norm.eps>=1e-5
    # Each first norm has |normalized x| <= sqrt(128), so |norm1 output| < 2e-35.
    # Products in conv1/2 are < 2e-71 even after summing 256 products.
    # Thus the residual into norm2 is < 3e-35, and its affine product is
    # < 2e-65, far below half the smallest float32 subnormal (2**-150).
    # Every norm2 output is therefore its bias exactly. The final norm
    # repeats this argument. Upstream attention stays finite for bounded
    # inputs: normalized observations <= sqrt(10), embeddings <= 1.001,
    # Q/K/V weights <=1e-36 and positive finite tau < exp(64).
    for layer in enc.attn_layers:
        assert type(layer) is EncoderLayer
        for p in layer.parameters():
            assert float(p.detach().abs().max())<=1e-36
        for norm in (layer.norm1,layer.norm2):
            assert type(norm) is torch.nn.LayerNorm and norm.normalized_shape==(128,) and norm.eps>=1e-5
    assert all(float(p.abs().max())<=1e-36 for p in enc.norm.parameters())
    assert all(float(p.abs().max())<=1e-36 for p in net.enc_embedding.value_embedding.parameters())
    assert float(net.enc_embedding.position_embedding.pe.abs().max())<=1.
    for projector in (net.tau_learner,net.delta_learner):
        assert float(projector.series_conv.weight.abs().max())<=1e-36
        for idx in (0,2):assert float(projector.backbone[idx].weight.abs().max())<=1e-36
        assert float(projector.backbone[0].bias.abs().max())<=1e-36
        assert float(projector.backbone[2].bias.abs().max())<=1.
        assert float(projector.backbone[4].weight.abs().max())<=1.
        assert projector.backbone[4].bias is None
    beta=enc.norm.bias.detach().cpu()
    pool=net.node_enc_reduc
    assert float(pool.attention.weight.abs().max())<=1.
    assert 1e-3<=abs(float(pool.attention.bias))<=1.
    with torch.no_grad():
        vector=pool(beta.reshape(1,1,128).expand(1,10,128)).reshape(128)
        for batch in (1,5,85,5000):
            actual=pool(beta.reshape(1,1,128).expand(batch,10,128))
            assert torch.equal(actual,vector.expand(batch,128))
    # Compare against the naturally computed original loss->latent points
    # from this run, not historical points or newly selected toy inputs.
    assert len(reference_rows)>=2
    for r in reference_rows:
        u=vector.numpy()[None,None,:].repeat(r['n_nodes'],0).repeat(5,1)
        t=decompose_representation_variance(u)
        for k in ('total','mean','node','trajectory','interaction','coordinate'):
            assert math.isclose(t[k],r[k],rel_tol=1e-10,abs_tol=0.),(k,t[k],r[k])
        assert all(r[k]==0. for k in ('node','trajectory','interaction'))
    return vector

def constant_prediction(model, x, state):
    """Use the historical CPU pooling operation for this near-zero SIS encoder."""


    n = x.shape[2]
    if float(np.max(np.abs(x))) > 1e6:
        raise ValueError('SIS prediction input exceeds the certified input range')
    if 'vector' not in state:
        _, u, b, _ = encoder_readout(model, x, 'cpu')
        if not np.array_equal(u, np.broadcast_to(u[:1, :1], u.shape)) or np.any(b != b[0]):
            raise ValueError('The original SIS prediction encoder did not return identical node embeddings')
        references = state.setdefault('references', [])
        references.append(dict(decompose_representation_variance(u), n_nodes=n))
        vector = u[0, 0].astype(np.float64)
        if len(references) == 2:
            state['vector'] = certify(model, references).detach().numpy().astype(np.float64)
    else:
        vector = state['vector']
    count = n * 5 * vector.size
    return [None, float(vector.var() * count / (count - 1)), 0.]


def embedding_indicators(h, u, b, sigma, scratch, device, dynamics, role, *, dense_sis=False):
    import torch


    n = h.shape[0]
    hidden = torch.as_tensor(h, device=device)
    if sigma is None:
        sigma = bandwidth(hidden[:, :, 0].reshape(-1, 128), scratch)
    if sigma is None or not np.isfinite(sigma):
        if RUN != 'published' and (dynamics,role)==('SIS','prediction'):
            # A refit need not collapse. If it does, TS has no starting bandwidth.
            fd = decompose_representation_variance(u)['coordinate']
            return [np.nan, fd, float(pdist(b.astype(np.float64)).mean())], np.nan
        raise ValueError(f'Undefined starting bandwidth for {dynamics} {role}')
    ends = torch.cat((hidden[:, :, 0].transpose(0, 1), hidden[:, :, -1].transpose(0, 1)), dim=1).double()
    distances = torch.cdist(ends, ends, compute_mode='donot_use_mm_for_euclid_dist')
    kernel = torch.exp(distances.square() * (-0.5 / sigma**2))
    square = kernel[:, :n, :n].mean((1, 2)) + kernel[:, n:, n:].mean((1, 2)) - 2 * kernel[:, :n, n:].mean((1, 2))
    if square.min().item() < -1e-12:
        raise ArithmeticError(f'Negative squared MMD for {dynamics} {role}')
    ts = square.clamp_min(0).sqrt().mean().item()
    pooled = torch.as_tensor(u, device=device).double()
    fd = float(pooled.mean((0, 1)).var(unbiased=False) * pooled.numel() / (pooled.numel() - 1))
    if dynamics == 'SIS' and dense_sis:
        nodes = torch.as_tensor(b, device=device).double()
        mean_distance = float(torch.cdist(nodes, nodes, compute_mode='donot_use_mm_for_euclid_dist').sum() / (n*(n-1)))
    elif dynamics == 'SIS':
        mean_distance = float(pdist(b.astype(np.float64)).mean())
    else:
        nodes = torch.as_tensor(b, device=device)
        # The original neuronal joint run accumulated node distances in float32.
        mean_distance = torch.pdist(nodes if role == 'joint' else nodes.double()).mean().item()
    return [ts, fd, mean_distance], sigma
