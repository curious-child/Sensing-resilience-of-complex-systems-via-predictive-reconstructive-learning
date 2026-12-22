"""Score each event once and apply the same nested rank gates to every model."""

import numpy as np
from scipy.stats import spearmanr

models=("joint","mixed60","mixed240","reconstruction","prediction","untrained")
labels=("Temporal shift","Feature dispersion","Node-dist. mean","Temporal–feature index")
thresholds=(0.,.4,.7)
min_side=3
distance_limit=10

def side(q,y,sl):
    q,y=q[sl],y[sl]
    if len(y)<min_side: return np.nan,np.nan,"fewer_than_three"
    net=float(y[-1]-y[0])
    if np.ptp(y)==0:return np.nan,net,"constant_side"
    return float(spearmanr(q,y).statistic),net,""

def score_path(key,kind,model,values,q,n,events):
    x=np.asarray(values,dtype=float)
    assert x.shape==(len(q),3) and np.array_equal(np.sort(n)[::-1],n)
    removed=n[0]-n
    base=x[0]
    why=["nonfinite_scalar" if not np.isfinite(col).all() else "nonpositive_intact_value" if start<=0 else ""
         for col,start in zip(x.T,base)]
    y=np.full_like(x,np.nan)
    for i,err in enumerate(why):
        if not err:y[:,i]=x[:,i]/base[i]
    y=np.column_stack((y,(y[:,0]+y[:,1])/2));why.append(why[0] or why[1])
    rows=[]
    for i,metric in enumerate(labels):
        sign=1 if i==2 else -1
        z=y[:,i]
        reason=why[i] or ("constant_path" if np.ptp(z)==0 else "")
        extrema=removed[z==(np.max(z) if i==2 else np.min(z))] if not reason else []
        for j,(l,h) in enumerate(events):
            pre=slice(events[j-1][1]+1 if j else 0,l)
            post=slice(h+1,events[j+1][0] if j+1<len(events) else len(q))
            a,b,c,e=np.nan,np.nan,np.nan,np.nan
            dist=np.nan
            issue=reason
            if not issue:
                a,b,le=side(q,z,pre);c,e,ri=side(q,z,post)
                issue=le or ri
                dist=int(np.maximum(0,np.maximum(removed[l]-extrema,extrema-removed[h])).min())
            row=dict(path=key,dynamic=key.split('/')[0],type=kind,model=model,metric=metric,
                     interval=j+1,start_removed=removed[l],end_removed=removed[h],pre_snapshots=len(q[pre]),
                     post_snapshots=len(q[post]),distance=dist,rho_pre=a,rho_post=c,net_pre=b,net_post=e,
                     undefined_reason=issue)
            for t in thresholds:
                # Round numerical noise at exact rational rank cutoffs.
                row[f"d{round(t*100)}"]=dist if not issue and min(sign*a,-sign*c)>t+1e-12 and min(sign*b,-sign*e)>0 else np.nan
            rows.append(row)
    return rows

def score(q,removed,y,events,peak,dyn):
    fin=np.isfinite(y)
    if not fin.any(): return False,False
    extreme=np.nanmax(y) if peak else np.nanmin(y)
    loc=removed[y==extreme]
    usable=False
    for j,(a,b) in enumerate(events):
        ia,=np.flatnonzero(np.isclose(q,a,rtol=0,atol=1e-12))
        ib,=np.flatnonzero(np.isclose(q,b,rtol=0,atol=1e-12))
        left=(q<a-1e-12)&fin
        right=(q>b+1e-12)&fin
        if j:left &= q>events[j-1][1]+1e-12
        if j+1<len(events):right &= q<events[j+1][0]-1e-12
        if min(left.sum(),right.sum())<min_side:continue
        usable=True
        if not np.any((removed[ia]-distance_limit<=loc)&(loc<=removed[ib]+distance_limit)): continue
        sign=1 if peak else -1
        for mask,desired in [(left,sign),(right,-sign)]:
            v=y[mask]
            if desired*(v[-1]-v[0])<=0 or not desired*spearmanr(q[mask],v).statistic>thresholds[1]+1e-12:break
        else:return True,True
    return False,usable
