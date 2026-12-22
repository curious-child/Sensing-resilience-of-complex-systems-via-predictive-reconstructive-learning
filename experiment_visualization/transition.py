"""Render the paired five-snapshot localization and classification results."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
ROLES = ['joint', 'reconstruction', 'prediction', 'untrained']
DYNAMICS = ['SIS', 'Neuronal']
CLASS_COLORS = ['#bd552d', '#1864a0', '#267862', '#727682']
CLASS_STYLES = ['-', '-', '--', ':']
RULE = '#bfccd5'
INK = '#172f40'
HILITE = '#deebf6'


def letter(fig, x, y, text):
    fig.text(x, y, text.upper(), ha='left', va='center', fontsize=11.5, weight='bold')


def localization(fig, scores):
    letter(fig,.009,.95,'d')
    ax = fig.add_axes([.043, .03, .942, .95])
    ax.axis('off')
    ax.set(xlim=(0, 1), ylim=(-.6, 10.3))
    centers = [.412, .581, .75, .919]
    ax.text(.666, 9.85, 'Critical-point prediction: MAE in nodes (relative MAE, %)', ha='center', va='center', weight='bold')
    ax.hlines(9.26, .330, .999, color=RULE, lw=.6)
    for x, s in zip([.003, .125], ['Dynamics', 'Path type']):
        ax.text(x, 8.63, s, va='center', weight='bold')
    for x, role in zip(centers, ROLES):
        ax.text(x, 8.63, role.capitalize(), ha='center', va='center', weight='bold')
    ax.hlines(8.03, 0, 1, color=RULE, lw=.75)
    labels = ['Continuous · random', 'Continuous · degree', 'All continuous paths', 'Discontinuous']
    for i, dyn in enumerate(DYNAMICS):
        for j, (group, name) in enumerate(zip(['random', 'degree', 'continuous', 'discontinuous'], labels)):
            y = 7.48 - i * 4.22 - j
            if j == 0:
                ax.text(.003, y, dyn, va='center', weight='bold', color='#234e6a')
            ax.text(.125, y, name, va='center')
            cells = [scores[dyn][role]['graph'][group] for role in ROLES]
            cells = [v['baseline'] for v in cells]
            best = min(v['r'][0] for v in cells)
            for x, v in zip(centers, cells):
                winner = v['r'][0] == best
                if winner:
                    ax.add_patch(Rectangle((x-.081, y-.435), .162, .87, fc=HILITE, ec='none'))
                ax.text(x, y, f"{v['a'][0]:.2f} ({v['r'][0]:.2f}%)", weight='bold' if winner else 'normal',
                        ha='center', va='center', fontsize=7.35)
        ax.hlines(7.48-i*4.22-3.57, 0, 1, color=RULE, lw=.65)


def classification(fig, staged, decimals=3):
    letter(fig,.009,.95,'b')
    ax=fig.add_axes([.035,.035,.622,.94])
    ax.axis('off')
    ax.set(xlim=(0,1),ylim=(-.48,12.25))
    centers=[.43,.587,.755,.919]
    ax.text(.666,11.81,'Classification F1',ha='center',va='center',weight='bold')
    ax.hlines(11.25,.330,.999,color=RULE,lw=.6)
    for x,label in zip([.003,.138],['Dynamics','Path class']):
        ax.text(x,10.67,label,va='center',weight='bold',fontsize=6.3)
    for x,role in zip(centers,ROLES):
        ax.text(x,10.67,role.capitalize(),ha='center',va='center',weight='bold',fontsize=6.2)
    ax.hlines(10.13,0,1,color=RULE,lw=.75)
    row_names=['Discontinuous','Cont. random','Cont. degree','Neutral','Macro-F1']
    for i,dyn in enumerate(DYNAMICS):
        group=staged['dynamics'][dyn]['groups']['all']
        columns=[]
        for role in ROLES:
            info=group['roles'][role]
            cm=np.asarray(info['confusions'])
            assert cm.shape==(10,4,4)
            f1=2*cm.diagonal(axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))
            np.testing.assert_allclose(f1.mean(),info['mean'])
            columns.append([*f1.mean(axis=0),info['mean']])
        for j,(name,values) in enumerate(zip(row_names,np.asarray(columns).T)):
            y=9.59-5.04*i-.95*j
            if j==0:
                ax.text(.003,y,dyn,va='center',weight='bold',color='#234e6a',fontsize=6.35)
            if j==4:
                ax.hlines(y+.48,.125,1,color=RULE,lw=.42)
            ax.text(.138,y,name,va='center',fontsize=6.5,weight='bold' if j==4 else 'normal')
            for x,v in zip(centers,values):
                winner=np.isclose(v,max(values),rtol=0,atol=1e-12)
                if winner:
                    ax.add_patch(Rectangle((x-.068,y-.385),.136,.77,fc=HILITE,ec='none'))
                ax.text(x,y,format(v,f'.{decimals}f'),ha='center',va='center',
                        weight='bold' if winner else 'normal')
        ax.hlines(y-.55,0,1,color=RULE,lw=.65)
        cms=np.asarray(group['roles']['joint']['confusions'])
        pct=(cms/cms.sum(axis=2,keepdims=True)).mean(axis=0)*100
        np.testing.assert_allclose(pct.sum(axis=1),100)
        cm=fig.add_axes([.775,.545-.41*i,.211,.29])
        cm.imshow(pct,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        cm.set_title(dyn,fontsize=6.5,pad=1,loc='left')
        cm.set_yticks(range(4),['Discont.','Cont. random','Cont. degree','Neutral'])
        cm.set_xticks(range(4),['Discont.','Cont.\nrandom','Cont.\ndegree','Neutral'])
        cm.tick_params(length=0,pad=1.5,labelsize=5.6,labelbottom=i==1)
        cm.set_ylabel('True',fontsize=6,labelpad=1)
        if i==1:cm.set_xlabel('Predicted class',fontsize=6.2,labelpad=1)
        for spine in cm.spines.values():spine.set_visible(False)
        for (t,p),v in np.ndenumerate(pct):
            cm.text(p,t,f'{v:.0f}%',ha='center',va='center',fontsize=6.2,color='white' if v>=55 else INK)


def example_pair(fig, example, state, left, first):
    x = np.asarray(example['removed'])
    p = np.asarray(example['prob'])
    r = np.asarray(state['removed'])
    values = np.asarray(state['states'])
    boundary = example['boundary']
    label = example['label']
    assert values.shape == (len(r), 16) and np.isfinite(values).all()
    assert set(x) <= set(r) and x.max() < boundary
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-9)
    right = min(r[-1], boundary+25)
    ax = fig.add_axes([left, .545, .187, .235])
    bx = fig.add_axes([left, .244, .187, .255], sharex=ax)
    use = r <= right
    ax.scatter(np.repeat(r[use], 16), values[use].ravel(), s=1.4, lw=0, c='#62717b', rasterized=True)
    family = 'WS' if example['family'] == 'WS' else 'Hyperbolic'
    types = ['Discontinuous', 'Continuous · random', 'Continuous · degree']
    ax.set_title(f"{family}\n{types[label]}", pad=2.5, fontsize=6.8, linespacing=1.0)
    ax.tick_params(axis='x', labelbottom=False, bottom=False)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    for k in [idx for idx in range(4) if idx != label] + [label]:
        bx.plot(x, p[:, k], color=CLASS_COLORS[k], ls=CLASS_STYLES[k], lw=1.25 if k==label else .95)
    bx.plot(x[-1], p[-1, label], 'o', ms=2.8, color=CLASS_COLORS[label], zorder=5)
    for a in [ax, bx]:
        a.axvline(boundary, lw=.75, color='#414b53', ls=(0, (3, 2)), zorder=0)
        a.tick_params(labelsize=6.2, pad=1.5)
    bx.set(xlim=(0, right), ylim=(-.05, 1.055), yticks=[0, .5, 1], yticklabels=['0', '.5', '1'])
    bx.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
    if first:
        ax.set_ylabel(r'$\langle x\rangle$', labelpad=1.5, fontsize=7)
        bx.set_ylabel('Class probability', labelpad=1, fontsize=7)


def probability_examples(fig, examples, states=None):
    letter(fig,.009,.95,'a')
    for i,dyn in enumerate(DYNAMICS):
        center=.263+.488*i
        fig.text(center,.963,dyn,ha='center',va='center',weight='bold',fontsize=8.4)
        fig.add_artist(Line2D([center-.205,center+.205],[.915]*2,color=RULE,transform=fig.transSubfigure,lw=.65))
        for j,e in enumerate(sorted(examples[dyn],key=lambda e:-e['label'])):
            example_pair(fig,e,states[e['key']],.068+.488*i+.225*j,first=j==0)
    fig.text(.52,.12,'Nodes removed',ha='center',fontsize=7)
    handles = [Line2D([], [], color=c, ls=s, lw=1.4) for c, s in zip(CLASS_COLORS, CLASS_STYLES)]
    handles.append(Line2D([], [], color='#414b53', lw=.8, ls=(0, (3, 2))))
    fig.legend(handles, ['Discontinuous', 'Continuous · random', 'Continuous · degree', 'Neutral', 'Critical point'],
               ncol=5, loc='lower center', bbox_to_anchor=(.5, .006), columnspacing=1.1,
               handlelength=1.7, handletextpad=.4, fontsize=6.8, frameon=False)


def localization_examples(fig, examples, states=None):
    labels = [['Discontinuous','Continuous · random','Continuous · degree'][e['label']] for e in examples]
    for center,dyn in zip([.254,.700],DYNAMICS):
        fig.text(center,.965,dyn,ha='center',va='center',weight='bold',fontsize=8.4)
        fig.add_artist(Line2D([center-.202,center+.202],[.912]*2,color=RULE,transform=fig.transSubfigure,lw=.65))
    cmap = mpl.colors.LinearSegmentedColormap.from_list('location_error', ['#efa26b', '#c65e34', '#812813'])
    displayed = []
    errors = []
    for e in examples:
        x = np.asarray(e['removed'])
        shown = np.arange(len(x))
        displayed.append(shown)
        lead = e['boundary']-x
        errors.extend((100*np.abs(np.asarray(e['baseline'])-lead).mean(axis=0)/e['boundary'])[shown])
    norm = mpl.colors.Normalize(0, max(5, 5*np.ceil(max(errors)/5)))
    for i, (e, label) in enumerate(zip(examples, labels)):
        x = np.asarray(e['removed'])
        boundary = e['boundary']
        predictions = np.asarray(e['baseline'])
        assert predictions.shape == (10, len(x)) and (predictions >= 0).all()
        assert (np.diff(x)>0).all() and x[-1] < boundary
        state = states[e['key']]
        r, trajectories = np.asarray(state['removed']), np.asarray(state['states'])
        assert trajectories.shape==(len(r),16) and np.isfinite(trajectories).all()
        assert len(set(r))==len(r) and set(x)<=set(r)
        median = np.median(trajectories, axis=1)
        shown = displayed[i]
        estimated = x+predictions.mean(axis=0)
        lead = boundary-x
        colors = cmap(norm((100*np.abs(predictions-lead).mean(axis=0)/boundary)[shown]))
        ax = fig.add_axes([.063+i*.221, .26, .171, .53])
        right = max(min(r[-1], boundary+25), estimated[shown].max()+.07*boundary)
        use = r <= right
        ax.scatter(np.repeat(r[use],16), trajectories[use].ravel(), s=5, c='#526571', lw=0, zorder=1)
        ax.plot(r[use], median[use], lw=1.25, color='#215877', zorder=2)
        if e['dynamic']=='Neuronal' and e['label']!=0:
            lo=trajectories.min(axis=1)
            branch=np.flatnonzero(use & (r>=boundary) & (lo<.5*median))
            if len(branch):
                lower=np.full(len(r),np.nan)
                for idx in branch:
                    lower[idx]=np.median(trajectories[idx][trajectories[idx]<.5*median[idx]])
                last=branch[-1]+1
                if last<len(r) and use[last] and np.ptp(trajectories[last])<1e-4:
                    lower[last]=median[last]
                ax.plot(r,lower,color='#215877',lw=1.15,zorder=2)
                j=branch[len(branch)//2]
                ax.annotate('Low branch',(r[j],lo[j]),xytext=(.35,.19),
                            textcoords='axes fraction',ha='center',fontsize=5.9,
                            color='#314856',arrowprops=dict(arrowstyle='-',color='#526571',lw=.65))
        ax.axvline(boundary, c='#414b53', ls=(0,(3,2)), lw=.85, zorder=1)
        y = median[np.searchsorted(r, x[shown])]
        ax.hlines(y, x[shown], estimated[shown], color=colors, lw=.9, zorder=3)
        ax.scatter(x[shown], y, s=13, fc='#8ecae4', ec='#285a75', lw=.55, zorder=6)
        ax.scatter(estimated[shown], y, s=16, marker='D', ec=colors, fc='white', lw=1.1, zorder=5)
        ax.set_xlim(0, right)
        ax.set_title(label, pad=3, fontsize=7.4)
        if i==0:
            ax.set_ylabel(r'$\langle x\rangle$', labelpad=2)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
        ax.tick_params(labelsize=6.6)
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.928,.294,.012,.46]))
    bar.set_label('Relative error (%)', fontsize=6.6, labelpad=2)
    bar.ax.tick_params(labelsize=6, pad=2)
    bar.outline.set_linewidth(.4)
    letter(fig, .009, .94, 'c')
    fig.text(.51,.124,'Nodes removed',ha='center',va='center',fontsize=7.1)
    handles = [Line2D([],[],color='#215877',lw=1.25),
               Line2D([],[],ls='none',marker='o',ms=3.3,mfc='#8ecae4',mec='#285a75',mew=.55),
               Line2D([],[],color='#c9774f',lw=.8,marker='D',markerfacecolor='white',markeredgecolor='#a7401e',ms=3.7),
               Line2D([],[],color='#414b53',ls=(0,(3,2)),lw=.85)]
    fig.legend(handles,['System activity','Observation','Prediction','Critical point'],ncol=4,frameon=False,
               loc='lower center',bbox_to_anchor=(.50,-.004),columnspacing=1.3,fontsize=6.8,handlelength=1.8)


def render(data, scores, destination, classification_decimals=3):
    mpl.rcParams.update({'font.family':"sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], 'font.size':7.25, 'pdf.fonttype':42, 'text.color':INK,
                         'axes.spines.right':False, 'axes.spines.top':False, 'axes.linewidth':.6,
                         'xtick.major.width':.55, 'ytick.major.width':.55, 'xtick.major.size':2.4,
                         'ytick.major.size':2.4})
    fig=plt.figure(figsize=(7.16,8.65))
    a,b,c,d=fig.subfigures(4,1,height_ratios=[2.38,2.48,1.99,1.80],hspace=0)
    probability_examples(a,data['examples_a'],data.get('example_states'))
    classification(b,scores['classification'],decimals=classification_decimals)
    localization_examples(c,data['examples_c'],data.get('example_states'))
    localization(d,scores['localization'])
    for ext in ['pdf', 'png']:
        fig.savefig(destination.with_suffix('.'+ext), dpi=500, facecolor='white')
    plt.close(fig)

from experiment_process.cache import DATA, ROLES, GROUPS, read


def plot(tables, dest):
    panels=dict(examples_a={},examples_c=[],example_states={},classification={'dynamics':{}},localization={})
    for dyn,z in tables.items():
        m=read(DATA/dyn/'transition_windows.npz')
        roles={}
        panels['classification']['dynamics'][dyn]={'groups':{'all':{'roles':roles}}}
        loc=panels['localization'][dyn]={}
        for role,cm,errors in zip(ROLES,z['confusions'],z['mae']):
            roles[role]=dict(confusions=cm,mean=(2*cm.diagonal(axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))).mean())
            loc[role]={'graph':{g:{'baseline':{'a':[a],'r':[r]}} for g,(a,r) in zip(GROUPS,errors)}}
        panels['examples_a'][dyn]=[]
        for letter in ('a','c'):
            for j,i in enumerate(m[letter]):
                name=letter+str(j)
                key=m['paths'][i]
                attack=key.split('/')[-2]
                with np.load(DATA/dyn/f'perturbation_300_{attack}.npz') as raw:
                    prefix='p'+str(list(raw['paths']).index(key))+'_'
                    n=raw[prefix+'n']
                    panels['example_states'][key]=dict(removed=n[0]-n,states=raw[prefix+'states'])
                e=dict(key=key,dynamic=dyn,label=int(m['label'][i]),family=key.split('/')[2].split('__')[0],
                       removed=m[name+'_removed'],boundary=m['boundary'][i])
                if letter=='a':
                    panels['examples_a'][dyn].append(dict(e,prob=z[name]))
                else:
                    panels['examples_c'].append(dict(e,baseline=z[name]))
    render(panels,panels,dest,classification_decimals=4)
