"""Figs. 3, 4, S1–S5. Only the scalar inputs come from experiment_results."""
from experiment_process.cache import DATA, read, DYNAMICS, RUN, RESULTS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
FAMILIES={'ER':'ER','WS':'WS','SBM':'SBM','SF':'SF','DCSBM':'DC-SBM','S1H2':'Hyperbolic'}
METRICS=['TS','FD','MNED']
STATE=r'$\langle x\rangle$'
ROLES=['joint','prediction','reconstruction','untrained']
ABL=[('Joint','#173e67','-'),('Prediction','#168473',(0,(4,2))),
     ('Reconstruction','#c35e2c',(0,(6,2,1.2,2))),('Untrained','#8c6091',(0,(1.2,1.5)))]
TUNING=[('Pretrained','#393B3D','-','o'),
        ('FT (target network type, 60)','#2676A6',(0,(6,2.4)),'s'),
        ('FT (mixed network types, 60)','#C45C24',(0,(5,1.8,1,1.8)),'^'),
        ('FT (mixed network types, 240)','#9B527F',(0,(1.1,1.9)),'D')]
VSTYLE=[('Total variance','#253e61','-'),('Feature dispersion','#b85220',(0,(4,2)))]
MODELS={'multitask':'Joint','reconstruction':'Reconstruction','untrained':'Untrained'}
COLORS=['#2071a5','#a66221','#387f70','#a35476']

def style_defaults():
    plt.rcParams.update({'font.family':"sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],'font.size':7,'axes.linewidth':.55,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                     'xtick.labelsize':6.7,'ytick.labelsize':6.7,
                     'xtick.major.width':.5,'ytick.major.width':.5,
                     'xtick.major.size':2.5,'ytick.major.size':2.5})

def plot(target, tables, folder):
    global src, base, refs, FIRST, SECOND, STAGE
    style_defaults()
    FIRST = SECOND = STAGE = folder
    attack = 'degree' if target in ('FigS3','FigS4') else 'random'
    src = {}
    for dyn in DYNAMICS:
        critical = read(DATA/dyn/'critical_points.npz')
        with np.load(DATA/dyn/f'perturbation_1000_{attack}.npz') as z:
            for i,path in enumerate(z['paths']):
                family = path.split('/')[2]
                k = attack+'/'+family
                guides = critical.get(k+'/objectives',critical[k]) if target in ('Fig4','FigS4','FigS5') else critical[k]
                x = dict(q=z[f'p{i}_q'],states=z[f'p{i}_states'],path=path,guides=guides)
                for field, a in tables.get(dyn,{}).items():
                    if field.startswith(k+'/'):
                        x[field.split('/')[-1]]=a
                src[dyn+'_'+family]=x
                if dyn=='SIS' and target in ('Fig4','FigS5'):
                    src['variance_'+family]=dict(q=x['q'], states=x['states'],
                        **{r:tables[dyn]['variance/'+family+'/'+r] for r in MODELS})
    base={family:src['SIS_'+family] for family in FAMILIES}
    refs={p['path']:p['guides'][0] for p in base.values()}
    {'Fig3': first, 'Fig4': second, 'FigS1':parameters, 'FigS2':transductive,
     'FigS3':tuning,'FigS4':ablation,'FigS5':variance}[target]()

def guide(k):return refs[base[k]['path']]
def graph(ax,q,y,style):
    _,colour,dash=style
    ax.plot(q,y,color=colour,linestyle=dash,lw=.96,solid_capstyle='round')

def tuning_curve(ax,q,y,index):
    _,color,dash,marker=TUNING[index]
    ax.plot(q,y,color=color,ls=dash,lw=.98,alpha=.96,solid_capstyle='round')
    # Stagger symbols in q so coincident traces can be identified in place.
    q=np.asarray(q)
    positions=(np.array([.10,.43,.76])+.06*index)*q[-1]
    ix=[np.abs(q-pos).argmin() for pos in positions]
    ax.plot(q[ix],np.asarray(y)[ix],ls='none',marker=marker,ms=2.65,
            mec=color,mew=.7,mfc='white',zorder=4)
def legends(fig,styles,y):
    handles=[Line2D([],[],color=c,ls=s,lw=1.6,label=l) for l,c,s in styles]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,y),ncol=len(styles),
               frameon=False,columnspacing=1.7,handlelength=2.5,fontsize=7.6,borderaxespad=0)
def style(ax,q,guides,bottom=False):
    for x in guides:
        assert np.isclose(q,x,rtol=0,atol=1e-12).any()
        ax.axvline(x,color='#767e82',ls=(0,(2.5,2.2)),lw=.65,zorder=0)
    ax.set_xlim(0,max(q))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,2.5,5,10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
    ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    ax.tick_params(axis='x',labelbottom=bottom,bottom=bottom,pad=2)
    ax.tick_params(axis='y',pad=2)
def cloud(ax,q,states):
    x=np.asarray(states,float)
    assert x.shape==(len(q),16) and np.isfinite(x).all()
    ax.scatter(np.repeat(q,16),x.ravel(),s=1.45,c='#626a70',edgecolors='none',alpha=1,rasterized=True)
def title(ax,k): ax.set_title(FAMILIES[k],fontweight='bold',fontsize=8.2,pad=3)
def grid(fig,outer,rows,labels,draw,wspace=.34,hspace=.14,label_offset=.060):
    gs=outer.subgridspec(rows,6,hspace=hspace,wspace=wspace)
    label_x=outer.get_position(fig).x0-label_offset
    for j,k in enumerate(FAMILIES):
        for i in range(rows):
            ax=fig.add_subplot(gs[i,j])
            if i==0:title(ax,k)
            if j==0:
                ax.set_ylabel(labels[i],fontsize=7,multialignment='center',ha='center',va='center')
                box=ax.get_position()
                ax.yaxis.set_label_coords(label_x,(box.y0+box.y1)/2,transform=fig.transFigure)
            draw(ax,k,i,rows)
def ratio(a):
    a=np.asarray(a,float)
    if a[0]==0 or not np.isfinite(a[0]):return None
    y=a/a[0]
    assert y[0]==1 and np.array_equal(np.isfinite(y),np.isfinite(a))
    return y
def save_path(fig,stem,pdf=None):
    fig.savefig(stem.with_suffix('.png'),dpi=330,facecolor='white')
    if pdf is None:fig.savefig(stem.with_suffix('.pdf'),facecolor='white')
    else:pdf.savefig(fig,facecolor='white')
    plt.close(fig)

def first():
    profiles = src
    fig=plt.figure(figsize=(8.5,10.7))
    area=fig.add_gridspec(2,1,left=.095,right=.982,top=.921,bottom=.056,hspace=.23)
    for j, dynamic in enumerate(('SIS', 'Neuronal')):
        def draw(ax, k, i, rows):
            p = profiles[dynamic + '_' + k]
            if i == 0:
                cloud(ax, p['q'], p['states'])
            else:
                for index, role in enumerate(('joint', 'special60', 'mixed60', 'mixed240')):
                    y = ratio(np.asarray(p[role], float)[:, i-1])
                    assert y is not None
                    tuning_curve(ax, p['q'], y, index)
            style(ax, p['q'], p['guides'], i == rows-1)
            # Keep each trace at its measured endpoint on a common removal scale.
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .5, 1], ['0', '0.5', '1.0'])
            ax.tick_params(axis='both', labelsize=10, pad=1.6)
            if i == 0:
                ax.title.set_fontsize(11.5)
            if ax.get_ylabel():
                # Offset the two long, rotated loss labels away from each other.
                label = ax.yaxis.label
                label.set_fontsize(10.5 if i else 12)
                offset = {1: 5, 2: -6}.get(i, 0)
                label.set_y(label.get_position()[1] + offset / (72 * fig.get_figheight()))
        grid(fig,area[j],6,[STATE,'Prediction\nloss','Reconstruction\nloss',*METRICS],draw,
             wspace=.49,hspace=.215,label_offset=.066)
        y=area[j].get_position(fig).y1+.033
        fig.text(.015,y,'AB'[j],fontsize=14,fontweight='bold')
        fig.text(.095,y,dynamic,fontsize=12,fontweight='bold')
        top_axes=fig.axes[-36::6]
        for start,label in [(0,'Continuous'),(3,'Discontinuous')]:
            left=top_axes[start].get_position().x0
            right=top_axes[start+2].get_position().x1
            bar_y=y-.005
            fig.add_artist(Line2D([left,left,right,right],[bar_y-.003,bar_y,bar_y,bar_y-.003],
                                  transform=fig.transFigure,color='#747b80',lw=.65))
            fig.text((left+right)/2,y,label,ha='center',fontsize=11.5)
    handles=[Line2D([],[],color=color,ls=dash,lw=1.05,marker=marker,ms=3.3,
                    mfc='white',mew=.8,label=name) for name,color,dash,marker in TUNING]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.996),ncol=4,
               frameon=False,columnspacing=1.1,handlelength=2.3,handletextpad=.48,
               fontsize=10.2,borderaxespad=0)
    fig.supxlabel('Removed-node fraction, q',y=.009,fontsize=11.5)
    save_path(fig,FIRST/'Fig3')

def check_variance():
    for family in FAMILIES:
        point = src['variance_' + family]
        for role in MODELS:
            matrix = np.asarray(point[role], float)
            np.testing.assert_allclose(matrix[:, 1:].sum(axis=1) / matrix[0, 0],
                                       matrix[:, 0] / matrix[0, 0], rtol=0, atol=1e-9)


def second():
    fig=plt.figure(figsize=(8.5,9.6))
    area=fig.add_gridspec(3,1,left=.087,right=.993,top=.929,bottom=.053,
                          height_ratios=[4,4,1.55],hspace=.32)
    legends(fig,ABL,.995)
    for block,dynamic in enumerate(['SIS','Neuronal']):
        def draw(ax,k,i,rows):
            bundle=src[dynamic+'_'+k];q=bundle['q']
            if i==0:cloud(ax,q,bundle['states'])
            else:
                for role,line in zip(ROLES,ABL):
                    y=ratio(np.array(bundle[role],float)[:,i-1])
                    if y is not None:graph(ax,q,y,line)
                    else:assert dynamic=='SIS' and role=='prediction' and i in (1,3)
            style(ax,q,[guide(k)] if dynamic=='SIS' else bundle['guides'],i==rows-1)
        grid(fig,area[block],4,[STATE,*METRICS],draw)
        box=area[block].get_position(fig)
        fig.text(.016,box.y1+.028,chr(65+block),weight='bold',fontsize=11)
        fig.text(.09,box.y1+.028,dynamic,weight='bold',fontsize=9)
    box=area[2].get_position(fig)
    fig.text(.016,box.y1+.028,'C',weight='bold',fontsize=11)
    fig.text(.09,box.y1+.028,'SIS · ER',weight='bold',fontsize=9)
    variance_styles = [(f'{label} ({side})', color, dash)
                       for (label, color, dash), side in zip(VSTYLE, ('left', 'right'))]
    legends(fig,variance_styles,box.y1+.044)
    sub=fig.add_gridspec(1,3,left=box.x0,right=.964,top=box.y1,bottom=box.y0,wspace=.40)
    v=src['variance_ER']
    for j,(role,name) in enumerate(MODELS.items()):
        ax=fig.add_subplot(sub[j])
        right=ax.twinx()
        right.spines['right'].set_visible(True)
        right.spines['left'].set_visible(False)
        right.spines['bottom'].set_visible(False)
        z=np.array(v[role]);q=v['q']
        style(ax,q,[guide('ER')],True)
        for axis, col, line_style, side in (
                (ax, 0, VSTYLE[0], 'left'), (right, -1, VSTYLE[1], 'right')):
            values=ratio(z[:,col])
            graph(axis,q,values,line_style)
            color=line_style[1]
            axis.spines[side].set_color(color)
            axis.tick_params(axis='y',colors=color,pad=2)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
            axis.ticklabel_format(axis='y',style='plain',useOffset=False)
            axis.margins(y=.06)
        ax.set_title(name,pad=3,fontsize=8,fontweight='bold')
        if j==0:
            ax.set_ylabel('Relative to intact',fontsize=7,ha='center',va='center')
            bounds=ax.get_position()
            ax.yaxis.set_label_coords(box.x0-.060,(bounds.y0+bounds.y1)/2,transform=fig.transFigure)
    fig.supxlabel('Removed-node fraction, q',y=.011,fontsize=8)
    save_path(fig,SECOND/'Fig4')

from matplotlib.ticker import FuncFormatter
import sys

T = sys.modules[__name__]
def save(fig,name):
    fig.savefig(STAGE/(name+'.pdf'),facecolor='white')
    fig.savefig(STAGE/(name+'.png'),dpi=400,facecolor='white')
    plt.close(fig)


def align_variance_axes(left, right, baseline):
    # Take each axis's own data range, then align the intact-network reference.
    axes = (left, right)
    bounds = []
    for axis in axes:
        lower, upper = axis.dataLim.intervaly
        lower = min(lower, baseline)
        upper = max(upper, baseline)
        span = upper - lower
        pad = 0.06 * (span if span > 0 else max(abs(baseline), 1))
        bounds.append((baseline - lower + pad, upper - baseline + pad))
    fractions = [below / (below + above) for below, above in bounds]
    below = max(fractions)
    above = 1 - min(fractions)
    reference_height = below / (below + above)
    for axis, (lower, upper) in zip(axes, bounds):
        span = max(lower / reference_height, upper / (1 - reference_height))
        axis.set_ylim(baseline - reference_height * span,
                      baseline + (1 - reference_height) * span)


def supplement_labels(ax, row):
    """Match Fig. 3 typography while keeping the sampled axis limits and ticks."""
    ax.tick_params(axis='y',labelsize=10,pad=1,length=2)
    ax.tick_params(axis='x',labelsize=10,pad=4.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:g}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:g}'))
    if row==0:
        ax.title.set_fontsize(11.5)
    if ax.get_ylabel():
        ax.yaxis.label.set_fontsize(10.5 if row else 12)


def variance():
    t=T
    t.check_variance()
    t.VSTYLE[1]=('Feature dispersion',t.VSTYLE[1][1],t.VSTYLE[1][2])
    t.SECOND=STAGE
    roles=[('multitask','Joint','#173e67','-'),('reconstruction','Reconstruction','#c35e2c','--'),
           ('untrained','Untrained','#8c6091','-.')]
    fig=plt.figure(figsize=(8.5,8.4))
    area=fig.add_gridspec(1,1,left=.115,right=.957,bottom=.073,top=.917)
    labels=[t.STATE,'Total variance', 'Feature\ndispersion','Node\ncontribution',
            'Trajectory\ncontribution\n'+r'($\times 10^{-3}$)','Interaction\ncontribution']
    # Stored columns: total, node, trajectory, interaction, feature dispersion.
    column_for_row={1:0,2:4,3:1,4:2,5:3}
    def draw(ax,k,i,rows):
        point=t.src['variance_'+k];q=point['q']
        t.style(ax,q,[t.guide(k)],i==rows-1)
        supplement_labels(ax,i)
        if i==0:
            t.cloud(ax,q,point['states'])
            return
        right=ax.twinx()
        right.spines['right'].set_visible(True)
        right.spines['left'].set_visible(False)
        right.spines['bottom'].set_visible(False)
        right.spines['right'].set_color(roles[-1][2])
        right.tick_params(axis='y',colors=roles[-1][2],pad=1,length=2,labelsize=10)
        if i==1:
            ax.axhline(1,color='#c4c9cc',lw=.45,zorder=0)
        for role,name,color,dash in roles:
            matrix=np.asarray(point[role],float)
            y=matrix[:,column_for_row[i]]/matrix[0,0]
            if i==1:
                components=matrix[:,1:]/matrix[0,0]
                error=float(np.max(np.abs(components.sum(axis=1)-y)))
                assert error<1e-9
            axis=right if role=='untrained' else ax
            axis.plot(q,y,color=color,ls=dash,lw=.95)
        if i==1:
            align_variance_axes(ax,right,1)
        else:
            # The intact network has a different component value for each model.
            ax.margins(y=.06)
            right.margins(y=.06)
        for axis in (ax,right):
            axis.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2,steps=[1,2,2.5,5,10]))
            scale=1000 if i==4 else 1
            axis.yaxis.set_major_formatter(FuncFormatter(lambda v,pos,s=scale: f'{s*v:g}'.replace('-', '−')))
    t.grid(fig,area[0],6,labels,draw,wspace=1.10,hspace=.22,label_offset=.072)
    fig.legend(handles=[Line2D([],[],color=c,ls=s,lw=1.4,label=f'{n} ({side} axis)')
                        for (_,n,c,s),side in zip(roles,('left','left','right'))],
               loc='upper center',bbox_to_anchor=(.5,.994),ncol=3,frameon=False,columnspacing=2.7,
               fontsize=10.2,borderaxespad=0)
    fig.supxlabel('Removed-node fraction, q',y=.009,fontsize=11.5)
    save(fig,'FigS5')


def ablation():
    t=T
    data=t.src
    fig=plt.figure(figsize=(8.5,8.7))
    area=fig.add_gridspec(2,1,left=.095,right=.978,bottom=.065,top=.913,hspace=.28)
    fig.legend(handles=[Line2D([],[],color=c,ls=s,lw=1.6,label=n) for n,c,s in t.ABL],
               loc='upper center',bbox_to_anchor=(.5,.996),ncol=4,frameon=False,columnspacing=1.7,
               handlelength=2.5,fontsize=10.2,borderaxespad=0)
    for block,dynamic in enumerate(('SIS','Neuronal')):
        def draw(ax,k,i,rows):
            p=data[dynamic+'_'+k];q=p['q']
            if i==0:t.cloud(ax,q,p['states'])
            else:
                for role,line in zip(t.ROLES,t.ABL):
                    y=t.ratio(np.asarray(p[role],float)[:,i-1])
                    if y is not None:t.graph(ax,q,y,line)
            t.style(ax,q,p['guides'],i==rows-1)
            supplement_labels(ax,i)
        t.grid(fig,area[block],4,[t.STATE,*t.METRICS],draw,wspace=.49,hspace=.215,label_offset=.066)
        y=area[block].get_position(fig).y1+.034
        fig.text(.015,y,'AB'[block],fontsize=14,weight='bold')
        fig.text(.095,y,dynamic,fontsize=12,weight='bold')
    fig.supxlabel('Removed-node fraction, q',y=.009,fontsize=11.5)
    save(fig,'FigS4')
TUNE_METRICS=['Prediction\nloss','Reconstruction\nloss',*METRICS]

def normalized(x):
    a=np.asarray(x,float)
    if not np.isfinite(a[0]) or a[0]==0:return np.full(len(a),np.nan)
    return a/a[0]


def compact(v,pos):
    for size,suffix in [(1e9,'G'),(1e6,'M'),(1e3,'k')]:
        if abs(v)>=size:return f'{v/size:.3g}{suffix}'
    return f'{v:.3g}'


def format_ax(ax,q,guides,bottom=False):
    T.style(ax,q,guides,bottom)
    ax.yaxis.set_major_formatter(FuncFormatter(compact))


def tuning():
    profiles = T.src
    fig=plt.figure(figsize=(8.5,10.16))
    g=fig.add_gridspec(2,1,left=.095,right=.978,bottom=.053,top=.929,hspace=.19)
    for block,dynamic in enumerate(('SIS','Neuronal')):
        def draw(ax,k,i,rows):
            row = profiles[dynamic + '_' + k]
            q = row['q']
            if i == 0:
                T.cloud(ax, q, row['states'])
            else:
                for index, role in enumerate(('joint', 'special60', 'mixed60', 'mixed240')):
                    matrix = np.asarray(row[role], float)
                    assert matrix.shape == (len(q), 5)
                    T.tuning_curve(ax, q, normalized(matrix[:, i-1]), index)
            format_ax(ax, q, row['guides'], i == rows-1)
            # The targeted-removal paths have different endpoints. Retain those
            # limits while matching the printed type sizes of the main figure.
            ax.tick_params(axis='both', labelsize=10, pad=1.6)
            if i == rows-1:
                ax.tick_params(axis='x', pad=3.5)
            ax.xaxis.set_major_formatter(FuncFormatter(compact))
            if i == 0:
                ax.title.set_fontsize(11.5)
            if ax.get_ylabel():
                label=ax.yaxis.label
                label.set_fontsize(10.5 if i else 12)
                offset={1: 7, 2: -8, 3: -5}.get(i,0)
                label.set_y(label.get_position()[1]+offset/(72*fig.get_figheight()))
        T.grid(fig,g[block],6,[T.STATE,*TUNE_METRICS],draw,wspace=.49,hspace=.23,label_offset=.066)
        y=g[block].get_position(fig).y1+.028
        fig.text(.015,y,'AB'[block],weight='bold',fontsize=14)
        fig.text(.095,y,dynamic,fontsize=12,weight='bold')
    handles=[Line2D([],[],color=c,ls=s,lw=1.05,marker=m,mfc='white',mew=.8,ms=3.3,label=n) for n,c,s,m in T.TUNING]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.996),ncol=4,
               frameon=False,columnspacing=1.1,handlelength=2.3,handletextpad=.48,
               fontsize=10.2,borderaxespad=0)
    fig.supxlabel('Removed-node fraction, q',y=.009,fontsize=11.5)
    save(fig,'FigS3')


def transductive():
    tasks=['Joint','Prediction','Reconstruction','Untrained']
    fig=plt.figure(figsize=(8.5,9.4))
    grid=fig.add_gridspec(2,1,left=.086,right=.952,bottom=.062,top=.922,hspace=.25)
    for block,dynamic in enumerate(('SIS','Neuronal')):
        source = DATA/dynamic/'transductive.npz' if RUN == 'published' else RESULTS/f'transductive_{dynamic}.npz'
        measured=read(source)
        def draw(ax,k,i,rows):
            p=T.src[dynamic+'_'+k];q=p['q']
            if i==0:T.cloud(ax,q,p['states'])
            else:
                a=measured[k+'_'+tasks[i-1]]
                prediction,=ax.plot(q,normalized(a[:,0]),color='#205c91',lw=.95)
                twin=ax.twinx();twin.spines['right'].set_visible(True)
                reconstruction,=twin.plot(q,normalized(a[:,1]),color='#b75a25',ls='--',lw=.95)
                for c,line in enumerate((prediction,reconstruction)):
                    np.testing.assert_array_equal(line.get_xdata(),q)
                    np.testing.assert_equal(line.get_ydata(),a[:,c]/a[0,c])
                twin.tick_params(axis='y',labelsize=10,colors='#b75a25',pad=1,length=2)
                twin.yaxis.set_major_locator(MaxNLocator(3));twin.yaxis.set_major_formatter(FuncFormatter(compact))
                ax.tick_params(axis='y',colors='#205c91')
                ax.margins(y=.06);twin.margins(y=.06)
            format_ax(ax,q,[T.guide(k)] if dynamic=='SIS' else p['guides'],i==rows-1)
            ax.set_xlim(0,1)
            ax.set_xticks([0,.5,1],['0','0.5','1.0'])
            ax.tick_params(axis='x',labelsize=10,pad=3.5)
            ax.tick_params(axis='y',labelsize=10,pad=1,length=2)
            if i==0:
                ax.title.set_fontsize(11.5)
            if ax.get_ylabel():
                label=ax.yaxis.label
                label.set_fontsize(10.5 if i else 12)
                # Leave extra space on both sides of the long Reconstruction label.
                offset={2:10,4:-10}.get(i,0)
                label.set_y(label.get_position()[1]+offset/(72*fig.get_figheight()))
        labels=[T.STATE,*tasks]
        T.grid(fig,grid[block],5,labels,draw,wspace=.91,hspace=.23,label_offset=.059)
        y=grid[block].get_position(fig).y1+.032
        fig.text(.015,y,'AB'[block],weight='bold',fontsize=14)
        fig.text(.086,y,dynamic,fontsize=12,weight='bold')
    fig.legend(handles=[Line2D([],[],color='#205c91',label='Prediction loss'),
                        Line2D([],[],color='#b75a25',ls='--',label='Reconstruction loss')],
               loc='upper center',bbox_to_anchor=(.5,.996),ncol=2,frameon=False,fontsize=10.2,borderaxespad=0)
    fig.supxlabel('Removed-node fraction, q',y=.009,fontsize=11.5)
    save(fig,'FigS2')
GROUPS = [
    ("Negative-edge sampling ratio", "negative_sampling_ratio", ["1", "3"]),
    ("Degree-loss weight", "degree_loss_weight", ["1", "10"]),
    ("Learning rate", "learning_rate", ["1e-3", "1e-4"]),
    ("Dropout", "dropout", ["0.05", "0.10", "0.20", "0.50"]),
]
PARAM_STYLES = [("#214E79", "-"), ("#B85425", (0, (4, 1.5)))]

def parameters():
    source=T
    shared={'negative_sampling_ratio_1','degree_loss_weight_1','learning_rate_1e-3'}
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42,
                         "axes.linewidth": .5, "path.simplify": False})
    # Match the page scale of Fig. 3; leave room for both y-axes between columns.
    fig = plt.figure(figsize=(8.5, 10.7))
    outer = fig.add_gridspec(5, 1, top=.965, bottom=.056, left=.043, right=.957, hspace=.10)
    fig.text(.25, .978, "Prediction loss", ha="center", fontsize=12, fontweight="bold")
    fig.text(.75, .978, "Reconstruction loss", ha="center", fontsize=12, fontweight="bold")
    count = 0
    pair_index = 0
    for group, (title, parameter, settings) in enumerate(GROUPS):
        for offset in range(0, len(settings), 2):
            pair = settings[offset:offset + 2]
            block = outer[pair_index].subgridspec(2, 2, height_ratios=(.16, 1), hspace=.27, wspace=.21)
            halves = [block[1, side].subgridspec(2, 3, hspace=.67, wspace=.93) for side in range(2)]
            header = fig.add_subplot(block[0, :])
            header.set_axis_off()
            if offset == 0:
                header.text(-.031, .55, "ABCD"[group], transform=header.transAxes,
                            fontsize=14, fontweight="bold", va="center")
            header.text(.01, .55, title, transform=header.transAxes,
                        fontsize=12, fontweight="bold", va="center")
            handles = []
            for setting, side, (color, style) in zip(pair, ("left", "right"), PARAM_STYLES):
                val = {"1e-3": r"$10^{-3}$", "1e-4": r"$10^{-4}$"}.get(setting, setting)
                handles.append(Line2D([], [], color=color, ls=style, lw=1.15, label=f"{val} ({side})"))
            header.legend(handles=handles, loc="center right", bbox_to_anchor=(1, .55),
                          ncol=2, frameon=False, fontsize=10.2, borderaxespad=0)
            for col, (family, family_name) in enumerate(source.FAMILIES.items()):
                q = np.asarray(source.T.base[family]["q"])
                guide = source.T.guide(family)
                assert np.any(q == guide) and q[0] == 0
                row, column = divmod(col, 3)
                for metric, half in enumerate(halves):
                    ax = fig.add_subplot(half[row, column])
                    right = ax.twinx()
                    right.spines["right"].set_visible(True)
                    right.spines[["top", "left", "bottom"]].set_visible(False)
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.set_title(family_name, fontsize=11.5, fontweight="bold", pad=5.5)
                    ax.axvline(guide, color="#85898B", ls=(0, (2.2, 2)), lw=.6, zorder=0)
                    for setting, axis, axis_side, (color, style) in zip(pair, (ax, right), ("left", "right"), PARAM_STYLES):
                        stem=f"{parameter}_{setting}"
                        raw=base[family]['joint' if stem in shared else stem][:,metric]
                        assert np.isfinite(raw[0]) and raw[0] > 0
                        y = raw / raw[0]
                        assert np.isfinite(y).sum() == len(q) - (5 if family == "S1H2" and metric == 1 else 0)
                        line, = axis.plot(q, y, color=color, ls=style, lw=.72)
                        np.testing.assert_equal(line.get_ydata(), y)
                        low, high = np.nanmin(y), np.nanmax(y)
                        margin = .065 * (high - low) if high > low else .05
                        axis.set_ylim(max(0, low-margin), high+margin)
                        axis.tick_params(axis="y", colors=color, width=.45, length=1.6, pad=1.1, labelsize=10)
                        axis.spines[axis_side].set_color(color)
                        axis.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
                        axis.yaxis.set_major_formatter(FuncFormatter(source.compact))
                        count += 1
                    ax.set_xlim(0, 1)
                    ax.set_xticks([0, .5, 1], ["0", "0.5", "1.0"])
                    bottom = pair_index == 4 and row == 1
                    ax.tick_params(axis="x", bottom=bottom, labelbottom=bottom, length=2, pad=3.6, labelsize=10)
            pair_index += 1
    assert count == 120
    fig.supxlabel("Removed-node fraction, q", fontsize=11.5, y=.009)
    save(fig, 'FigS1')
