"""Figs. 5, S6–S8. Baselines in measurement order, three learned indicators in the cache."""
from experiment_process.cache import DATA, read
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
FAMILIES={"ER":"ER","WS":"WS","SBM":"SBM","SF":"SF","DCSBM":"DC-SBM","S1H2":"Hyperbolic"}
GROUPS=[(dyn,attack) for dyn in ("SIS","Neuronal") for attack in ("random","degree")]
LABELS=[r"$\langle x\rangle$","TS","FD","MNED","Temporal–\nfeature index",
        "AR1","SD","DEV","stPCA","stARC","GBB\nreturn time","Max. k-core","GDM"]
BLUE="#205c91"; INK="#384852"; ORANGE="#b75a25"
PANELS=[(0,None),(1,2),(3,4),(5,6),(8,9),(7,None),(10,None),(11,None),(12,None)]

def compact_tick(x,pos):
    for scale,suffix in [(1e12,"T"),(1e9,"G"),(1e6,"M"),(1e3,"k")]:
        if abs(x)>=scale:return f"{x/scale:.3g}{suffix}"
    return f"{x:.3g}"
def set_style():
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],"font.size":7.6,"axes.linewidth":.55,
  "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42,"xtick.labelsize":6.7,"ytick.labelsize":6.7,
  "xtick.major.width":.5,"ytick.major.width":.5,"xtick.major.size":2.3,"ytick.major.size":2.3})


def plot(dynamic, attack, data, publication):
    set_style()
    cache={}
    measured=read(DATA/dynamic/'baseline_measurements.npz')
    g=read(DATA/dynamic/'critical_points.npz')
    with np.load(DATA/dynamic/f'perturbation_1000_{attack}.npz') as z:
        for i,path in enumerate(z['paths']):
            family=path.split('/')[2]
            key=f"{dynamic}_{attack}_{family}/"
            k=attack+'/'+family
            cache[key+'guides']=g.get(k+'/baseline',g[k])
            for field in ['q','states']:
                cache[key+field]=z[f'p{i}_'+field]
            ts,fd,mned=data[k].T
            series=[ts,fd,mned,(ts+fd)/2,*measured[k].T]
            for j,v in enumerate(series,1):
                cache[key+('return_time' if j==10 else 'curve_'+str(j))]=v
    name = dynamic + "_" + attack
    supplement=(dynamic,attack)!=("SIS","random")
    if supplement:
        # Use the same type scale as Fig. 3 and leave space for paired y axes.
        fig=plt.figure(figsize=(8.5,8.5))
        gs=fig.add_gridspec(len(PANELS),6,left=.092,right=.906,top=.956,bottom=.073,wspace=1.45,hspace=.29)
    else:
        fig=plt.figure(figsize=(10.3,7.35))
        gs=fig.add_gridspec(len(PANELS),6,left=.074,right=.928,top=.965,bottom=.062,wspace=.76,hspace=.21)
    for j, (family, display) in enumerate(FAMILIES.items()):
        key = f"{name}_{family}"
        q, state, guides, slow = (cache[f"{key}/{field}"] for field in ("q", "states", "guides", "return_time"))
        curves = {i:cache[f"{key}/curve_{i}"] for i in (*range(1,10),11,12)}
        assert state.shape == (len(q),16)
        assert all(np.any(np.isclose(q,g,rtol=0,atol=1e-12)) for g in guides)
        for row,(i,right) in enumerate(PANELS):
            ax=fig.add_subplot(gs[row,j])
            left_color=BLUE if right is not None else INK
            if i==0:
                ax.set_title(display,fontweight="bold",fontsize=8.8,pad=4)
                ax.scatter(np.repeat(q,16),state.ravel(),s=1.55,color="#686d70",edgecolors="none",rasterized=True)
            elif i==10:
                # Adjacent snapshots may lie on different stable branches. Isolated finite observations remain visible.
                ax.plot(q,slow,color=INK,lw=.9,marker=".",ms=1.3)
            else:
                ax.plot(q,curves[i],color=left_color,lw=1,drawstyle="steps-post" if i==11 else "default")
            if right is not None:
                twin=ax.twinx()
                twin.spines["right"].set_visible(True)
                twin.spines["right"].set_color(ORANGE)
                twin.spines["left"].set_visible(False);twin.spines["bottom"].set_visible(False)
                twin.plot(q,curves[right],color=ORANGE,ls=(0,(4,2)),lw=.98)
                twin.tick_params(axis="y",colors=ORANGE,pad=1.7)
                ax.tick_params(axis="y",colors=BLUE)
                ax.spines["left"].set_color(BLUE)
                twin.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
                twin.yaxis.set_major_formatter(FuncFormatter(compact_tick))
                ax.margins(y=0.05)
                twin.margins(y=0.05)
                if j==len(FAMILIES)-1:twin.set_ylabel(LABELS[right],color=ORANGE,fontsize=7.7)
            for g in guides:ax.axvline(g,color="#858a8e",ls=(0,(2.4,2)),lw=.66,zorder=0)
            if j==0:ax.set_ylabel(LABELS[i],color=left_color,fontsize=7.7)
            ax.set_xlim(q[0],q[-1]);ax.tick_params(axis="x",bottom=i==12,labelbottom=i==12,pad=1.4)
            ax.tick_params(axis="y",pad=1.8)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,2.5,5,10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2,integer=i==11))
            ax.yaxis.set_major_formatter(FuncFormatter(compact_tick))
            ax.yaxis.get_offset_text().set_fontsize(5.5)
            if supplement:
                ax.tick_params(axis="y",labelsize=10,pad=1,length=2)
                ax.tick_params(axis="x",labelsize=10,pad=3.5)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=2,steps=[1,2,3,5,10]))
                ax.xaxis.set_major_formatter(FuncFormatter(compact_tick))
                if i==0:ax.title.set_fontsize(11.5)
                box=ax.get_position()
                mid=(box.y0+box.y1)/2
                if j==0:
                    ax.yaxis.label.set(fontsize=10.5 if i else 12,va="center")
                    ax.yaxis.set_label_coords(.029,mid,transform=fig.transFigure)
                if right is not None:
                    twin.tick_params(axis="y",labelsize=10,pad=1,length=2)
                    if j==len(FAMILIES)-1:
                        twin.yaxis.label.set(fontsize=10.5,va="center")
                        twin.yaxis.set_label_coords(.971,mid,transform=fig.transFigure)
    fig.supxlabel("Removed-node fraction, q",fontsize=11.5 if supplement else 8,y=.009)
    fig.savefig(publication.with_suffix(".png"),dpi=320)
    fig.savefig(publication.with_suffix(".pdf"))
    plt.close(fig)
