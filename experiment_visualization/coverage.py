"""Figs. 6, S9 and S10 from per-path distances and baseline counts."""
from experiment_process.cache import DATA, read
from experiment_process.scoring import labels, models, distance_limit as window
import math
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


groups=[("SIS","continuous",180),("SIS","discontinuous",90),
        ("Neuronal","continuous",176),("Neuronal","discontinuous",94)]
levels=(80,85,90,95,100)
names=["Joint","FT (60)","FT (240)","Reconstruction","Prediction","Untrained"]
colors=["#184789","#008266","#cb491b","#884a9d","#a36c00","#333333"]
styles=["-","--","-.",(0,(5,2,1,2)),(0,(2,1.5)),":"]
markers=["o","s","^","D","+","x"]
headers=["TS","FD","MNED","Temporal–\nfeature index","Combined\ncoverage"]
def set_style():
    mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],"font.size":7,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.linewidth":.55,"xtick.major.size":2,"ytick.major.size":2})

def summarize(table):
    paths=table.groupby(["dynamic","type","model","path","metric"])[["d0","d40","d70"]].min()
    assert len(paths)==540*6*4
    a=paths.fillna(np.inf).to_numpy()
    assert (a[:,0]<=a[:,1]).all() and (a[:,1]<=a[:,2]).all()
    union=paths.groupby(level=["dynamic","type","model","path"]).min()
    first=union.to_numpy()
    xmax=math.ceil(np.nanmax(first)/10)*10
    ts=np.arange(xmax+1)
    data={}
    for dyn,kind,n in groups:
        for model in models:
            block=paths.loc[dyn,kind,model].reindex(columns=["d0","d40","d70"])
            for tag in (0,40,70):
                x=block["d"+str(tag)].unstack().reindex(columns=labels).fillna(np.inf).to_numpy()
                assert x.shape==(n,4)
                v=x.min(axis=1)
                hits=np.r_[(x<=window).sum(axis=0),(v<=window).sum()]
                counts=np.searchsorted(np.sort(v),ts,side="right")
                assert counts[window]==hits[-1] and counts[-1]==np.isfinite(v).sum()
                pairs=[]
                for level in levels:
                    steps=np.flatnonzero(100*counts>=level*n)
                    mean=np.nan;k=np.nan;num=np.nan;maximum_distance=np.nan
                    if len(steps):
                        k=int(steps[0]);sel=v[v<=k];num=len(sel)
                        mean=float(sel.mean())
                        maximum_distance=int(sel.max())
                        assert maximum_distance==k
                        assert num==counts[k] and np.isclose(mean,np.dot(np.diff(counts[:k+1],prepend=0),ts[:k+1])/num)
                    pairs.append((mean,maximum_distance))
                data[tag,dyn,kind,model]=hits,counts,pairs
    return data,ts


def plot(target, tables, dest):
    rows=[]; baseline=[]
    for dyn,z in tables.items():
        kinds=read(DATA/dyn/'critical_points.npz')['discontinuous']
        dist=z['distance'].astype(float)
        dist[dist<0]=np.nan
        for i,kind in enumerate(('continuous','discontinuous')):
            subset=dist[kinds==i]
            total=len(subset)
            for path,values in enumerate(subset):
                for model,arr in zip(models,values):
                    for metric,v in zip(labels,arr):
                        rows.append((dyn,kind,model,path,metric,*v))
            passed=(subset[:,0,:,1]<=window)
            for idx,metric in enumerate((*labels,'Combined coverage')):
                count=passed[:,idx].sum() if idx<4 else passed.any(1).sum()
                baseline.append((dyn,kind,metric,count,total,total))
            for method,(num,valid) in zip(('AR1','SD','DEV','stPCA','stARC','GBB return time','Core index','Core size','GDM'),z['baselines'][i]):
                baseline.append((dyn,kind,method,num,valid,total))
    table=pd.DataFrame(rows,columns=['dynamic','type','model','path','metric','d0','d40','d70'])
    baseline_frame=pd.DataFrame(baseline,columns=['dynamics','transition','method','passed','with_three_points_per_side','total'])
    data,ts=summarize(table)
    tag={'Fig6':40,'FigS9':0,'FigS10':70}[target]
    # S9/S10 occupy the full text width. Their 10 pt ticks have the same
    # printed scale as Fig. 3 (8.5 in at 0.78 linewidth). Keep Fig. 6 separate.
    supplementary = tag in (0, 70)
    if supplementary:
        fig=plt.figure(figsize=(8.5/.78,8.4))
        letters=[(.012,.993,"A"),(.525,.993,"B"),(.012,.393,"C"),(.533,.393,"D")]
        grid=fig.add_gridspec(2,2,left=.075,right=.495,top=.881,bottom=.485,wspace=.22,hspace=.34)
        table_box=[.525,.396,.47,.596]
        tick_size=10
        axis_size=10.5
        table_size=10
    else:
        fig=plt.figure(figsize=(7.2,7.35))
        letters=[(.017,.987,"A"),(.528,.987,"B"),(.017,.385,"C"),(.525,.385,"D")]
        grid=fig.add_gridspec(2,2,left=.077,right=.495,top=.876,bottom=.468,wspace=.22,hspace=.35)
        table_box=[.529,.405,.463,.555]
        tick_size=6.3
        axis_size=6.7
        table_size=6.1
    for x,y,l in letters:
        fig.text(x,y,l,fontsize=14 if supplementary else 10,weight="bold",va="top")
    handles=[Line2D([],[],color=c,ls=s,lw=1.1,label=m,marker=marker,ms=3.5,
                    markerfacecolor="white",markeredgewidth=.85)
             for c,s,m,marker in zip(colors,styles,names,markers)]
    legend_y=.997 if supplementary else .982
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.286,legend_y),ncol=3,frameon=False,
               fontsize=10.2 if supplementary else 6.3,columnspacing=1.1,handlelength=1.6,handletextpad=.4)
    for idx,(dyn,kind,n) in enumerate(groups):
        ax=fig.add_subplot(grid[idx//2,idx%2])
        zero_models=[]
        for i in reversed(range(len(models))):
            counts=data[tag,dyn,kind,models[i]][1][:16]
            percent=100*counts/n
            ax.step(ts[:16],percent,where="post",color=colors[i],ls=styles[i],lw=1.05)
            # Stagger symbols at actual integer tolerances so coincident traces remain legible.
            mark=np.arange(i+1,16,6)
            ax.plot(ts[mark],percent[mark],ls="none",marker=markers[i],ms=3.5,
                    color=colors[i],markerfacecolor="white",markeredgewidth=.85,zorder=4)
            if not counts.any():
                zero_models.append(names[i])
        if len(zero_models)>1:
            ax.annotate(" & ".join(reversed(zero_models)),xy=(14.4,0),xytext=(0,4),
                        textcoords="offset points",ha="right",fontsize=10 if supplementary else 5.7,color="#303030")
        ax.grid(axis="y",lw=.4,color="#e0e4e7");ax.set_axisbelow(True)
        ax.set(xlim=(0,15),ylim=(-3,104),yticks=[0,50,100],xticks=[0,5,10,15])
        ax.tick_params(labelsize=tick_size,pad=2)
        if idx<2:ax.set_title(kind.capitalize(),fontsize=11.5 if supplementary else 7,weight="bold",pad=4)
        if idx%2==0:ax.set_ylabel(dyn+"\nPassing paths (%)",fontsize=axis_size,labelpad=1)
        else:ax.tick_params(labelleft=False)
    fig.text(.286,.432 if supplementary else .424,"Distance tolerance from transition (nodes)",
             ha="center",fontsize=11.5 if supplementary else 7)
    ax=fig.add_axes(table_box);ax.axis("off");ax.set(xlim=(0,1),ylim=(30.1,-.4))
    xx=[.261,.392,.523,.654,.785,.933]
    ax.add_patch(Rectangle((.464,-.35),.118,30,facecolor="#edf4fa",lw=0))
    for x,k in zip(xx,[str(l)+"%" for l in levels]+["Max. (%)"]):ax.text(x,.47,k,ha="center",fontsize=table_size,weight="bold")
    for k,(dyn,kind,n) in enumerate(groups):
        y=1.64+k*7.13
        ax.text(.003,y,f"{dyn} · {kind} (n = {n})",weight="bold",fontsize=10.5 if supplementary else 6.3)
        for i,model in enumerate(models):
            yy=y+.92*(i+1);_,count,pairs=data[tag,dyn,kind,model]
            ax.text(.01,yy,names[i],fontsize=table_size,color=colors[i])
            for x,(v,mx) in zip(xx,pairs):
                ax.text(x,yy,f"{v:.1f} ({mx})" if np.isfinite(v) else "—",ha="center",fontsize=10 if supplementary else 6.25)
            ax.text(xx[-1],yy,f"{100*count[-1]/n:.1f}%",ha="center",fontsize=10 if supplementary else 6.2)
    for idx,(dyn,kind,n) in enumerate(groups):
        if supplementary:
            x=.104+.431*(idx//2);y=.184 if idx%2==0 else .012
            width=.415
            head_y=.37 if idx%2==0 else .155
        else:
            x=.135+.425*(idx//2);y=.188 if idx%2==0 else .034
            width=.389
            head_y=.363 if idx%2==0 else .167
        h=fig.add_axes([x,y,width,.134 if supplementary else .127])
        mat=np.stack([data[tag,dyn,kind,m][0] for m in models]);pct=mat*100/n
        im=h.imshow(pct,aspect="auto",vmin=0,vmax=100,cmap="Blues",interpolation="nearest")
        h.set(xticks=np.arange(5),yticks=np.arange(6),yticklabels=names if idx<2 else [""]*6)
        h.set_xticklabels(headers if idx%2==0 else [""]*5);h.xaxis.tick_top()
        h.tick_params(length=0,pad=2,labelsize=table_size)
        for sp in h.spines.values():sp.set_visible(False)
        for z in np.arange(.5,5):h.axhline(z,color="white",lw=.6)
        for z in np.arange(.5,4):h.axvline(z,color="white",lw=.6)
        h.axvline(3.5,color="white",lw=2.4)
        for i in range(6):
            for j in range(5):
                h.text(j,i,f"{pct[i,j]:.1f}% ({mat[i,j]})",ha="center",va="center",fontsize=tick_size,
                       color="white" if pct[i,j]>=60 else "#142b42")
                if mat[i,j]>0 and mat[i,j]==mat[:,j].max():
                    h.add_patch(Rectangle((j-.48,i-.48),.96,.96,ec="#b62936",fc="none",lw=.8))
        fig.text(x+width/2,head_y,
                 f"{dyn} · {kind} (n = {n})",ha="center",fontsize=11.5 if supplementary else 7.2,weight="bold")
    ca=fig.add_axes([.959,.012,.008,.306] if supplementary else [.963,.034,.008,.281])
    cb=fig.colorbar(im,cax=ca,ticks=[0,50,100])
    cb.ax.tick_params(labelsize=10 if supplementary else 5.4,length=1.5,pad=1);cb.outline.set_visible(False)

    if tag==40:
        append_baseline(fig,data,groups,baseline_frame)
    for ext in ("pdf","png"):
        fig.savefig(dest/(target+"."+ext),dpi=450,facecolor="white",
                    **({} if supplementary else dict(bbox_inches="tight",pad_inches=.045)))
    plt.close(fig)
def draw(fig, rect, groups, folder):
    table = folder.set_index(["dynamics","transition","method"])
    columns = [
        ("Temporal shift","TS"), ("Feature dispersion","FD"),
        ("Node-dist. mean","MNED"), ("Temporal–feature index","Temporal–\nfeature"),
        ("Combined coverage","Combined\ncoverage"),
        ("AR1","AR1"), ("SD","SD"), ("DEV","DEV"), ("stPCA","stPCA"),
        ("stARC","stARC"), ("GBB return time","GBB\nreturn time"),
        ("Core index","Core\nindex"), ("Core size","Core\nsize"), ("GDM","GDM")]
    ax=fig.add_axes(rect)
    xs=[j + .14*(j>=4) + .66*(j>=5) + .66*(j>=11) for j in range(len(columns))]
    combined=next(i for i,(key,_) in enumerate(columns) if key=="Combined coverage")
    ax.axvline((xs[combined-1]+xs[combined])/2,ymin=.02,ymax=.98,color="#9ba8b3",lw=.5)
    for i,(dyn,kind) in enumerate(groups):
        entries=[table.loc[dyn,kind,m] for m,_ in columns]
        best=max(row.passed for j,row in enumerate(entries) if j!=combined)
        for j,(x,row) in enumerate(zip(xs,entries)):
            rate=row.passed/row.total
            ax.add_patch(Rectangle((x-.49,i-.47),.98,.94,
                fc=plt.cm.Blues(.055+.9*rate) if row.with_three_points_per_side else "#ededed",lw=0))
            if j!=combined and row.passed==best and best>0:
                ax.add_patch(Rectangle((x-.475,i-.455),.95,.91,fc="none",ec="#ae2338",lw=1.15))
            ax.text(x,i,f"{100*rate:.1f}" if row.with_three_points_per_side else "—",ha="center",va="center",
                    fontsize=6.6,weight="bold" if j==combined else "normal",color="white" if rate>.65 else "#142a3d")
    ax.set(xlim=(-.55,xs[-1]+.55),ylim=(3.55,-.55),xticks=xs,xticklabels=[v for _,v in columns],
           yticks=range(4),yticklabels=[f"{d} · {k}" for d,k in groups])
    ax.tick_params(length=0,labelsize=6.1,pad=2)
    ax.xaxis.tick_top()
    for a,b,title in [(0,4,"Representation"),(5,10,"Dynamics"),(11,13,"Structure")]:
        ax.annotate(title,((xs[a]+xs[b])/2,-.55),xytext=(0,19),textcoords="offset points",
                    ha="center",va="bottom",fontsize=7,weight="bold",annotation_clip=False)
    ax.spines[:].set_visible(False)
    return table


def append_baseline(fig,data,groups,folder):
    old_d=next(t for t in fig.texts if t.get_text()=="D")
    old_d.remove()
    fig.text(.017,-.01,"D",va="top",fontsize=10,weight="bold")
    table=draw(fig,[.14,-.21,.84,.125],[(d,t) for d,t,_ in groups],folder)
    for d,t,n in groups:
        row=table.loc[d,t,"Combined coverage"]
        assert row.passed==data[40,d,t,"joint"][0][-1] and row.total==n
