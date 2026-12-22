"""Fig. 7 and Figs. S11–S12, from the same per-trial scores."""
from experiment_process.cache import RATIOS
from . import class_axes as rp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
LABELS = {"mlp": "PRISM-MLP: original mean", "node_attention": "PRISM-MLP: node attention",
          "resinf": "ResInf", "knn": "PRISM-KNN", "gbb": "GBB"}
COLORS = {"mlp": "#C44E52", "node_attention": "#2166AC", "resinf": "#D99B00",
          "knn": "#6A51A3", "gbb": "#6F6F6F"}
MARKERS = {"mlp": "o", "node_attention": "s", "resinf": "v", "knn": "^", "gbb": "D"}
def _curve(ax, values, method, *, label=None):
    mean = values.mean(axis=1)
    errors = np.maximum(np.stack((mean-values.min(axis=1), values.max(axis=1)-mean)), 0.)
    ax.errorbar(RATIOS, mean, yerr=errors, color=COLORS[method], marker=MARKERS[method],
                markeredgecolor="white", markeredgewidth=.35, ms=3.6, lw=1.2,
                capsize=2.3, capthick=.8, elinewidth=.8,
                label=LABELS[method] if label is None else label,
                linestyle="--" if method == "node_attention" else "-")


def _baseline(ax, entry):
    ax.plot(RATIOS, np.full(10, entry["gbb_f1"]), color=COLORS["gbb"],
            marker=MARKERS["gbb"], ms=2.8, ls=(0, (3, 2)), lw=1., label=LABELS["gbb"])

ABLATION_ROLES={
    'reconstruction':('Reconstruction','#188C80','s','--'),
    'prediction':('Prediction','#5795C8','X','-.'),
    'untrained':('Untrained','#747A84','P',':'),
}

def draw_knn_ablation(axis, values, *, label, color, marker, line, joint=False,
                      ratios=RATIOS, show_errors=True):
    from matplotlib.colors import to_rgba

    mean = values.mean(axis=1)
    if show_errors:
        errors = np.maximum(np.stack((mean-values.min(axis=1), values.max(axis=1)-mean)), 0.)
        axis.errorbar(ratios, mean, yerr=errors, fmt='none',
                      ecolor=to_rgba(color, .48), capsize=1.6, capthick=.55,
                      elinewidth=.58, zorder=2)
    axis.plot(ratios, mean, color=color, label=label, marker=marker, linestyle=line,
              markersize=2.75 if joint else 2.45, linewidth=1.30 if joint else 1.0,
              markeredgecolor='white', markeredgewidth=.23, zorder=5 if joint else 4)


def ablation_curves(axis,indices,knn_indices,task,roles=ABLATION_ROLES,*,quiet_errors=False):
    curve_values=[]
    for role in roles:
        title,color,marker,line=ABLATION_ROLES[role]
        vals=matrix(indices,task,role)
        assert np.isfinite(vals).all() and (vals>=0).all() and (vals<=1).all()
        if quiet_errors:
            draw_knn_ablation(axis, vals, label=title, color=color, marker=marker, line=line)
        else:
            mean=vals.mean(1)
            axis.errorbar(RATIOS,mean,yerr=np.stack((mean-vals.min(1),vals.max(1)-mean)),
                          color=color,label=title,marker=marker,ls=line,lw=1.05,ms=3.6,
                          capsize=1.65,elinewidth=.65)
        curve_values.extend(vals.ravel())
    return curve_values


def fit_y(axis,values,*,ticks=5):
    from matplotlib.ticker import MaxNLocator

    lo,hi=min(values),max(values)
    pad=max(.012,.055*(hi-lo))
    support=(max(0.,lo-pad),min(1.025,hi+pad))
    assert support[0]<=lo<=hi<=support[1]
    axis.set_ylim(*support)
    axis.yaxis.set_major_locator(MaxNLocator(ticks))
    return support


def neuron_comparison(axis,cur,old,knn_values,neuronal):
    neuronal._curve(axis,neuronal.score_matrix(cur,'mlp'),'mlp',label='PRISM-MLP')
    neuronal._curve(axis,neuronal.score_matrix(old,'resinf'),'resinf',label='ResInf')
    neuronal._curve(axis,knn_values,'knn',label='KNN')
    neuronal._baseline(axis,cur)
    axis.set_title('Neuronal · supervised methods',loc='left',fontweight='semibold')


def draw_joint(axis, values, ratios=RATIOS, show_errors=True):
    from experiment_visualization.class_axes import COLORS, MARKERS

    draw_knn_ablation(axis, values, label='Joint', color=COLORS['knn'], marker=MARKERS['knn'], line='-',
                      ratios=ratios, show_errors=show_errors, joint=True)


def high_label_zoom(axis, joint, ablation, task):
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator

    ratios = np.asarray(RATIOS)
    selected = ratios >= .2
    zoom = axis.inset_axes([.575, .13, .397, .34], facecolor='white')
    means = [joint[selected].mean(axis=1)]
    for role in ('reconstruction', 'untrained'):
        label, color, marker, line = ABLATION_ROLES[role]
        values = matrix(ablation, task, role)[selected]
        means.append(values.mean(axis=1))
        draw_knn_ablation(zoom, values, label=label, color=color, marker=marker,
                          line=line, ratios=ratios[selected], show_errors=False)
    draw_joint(zoom, joint[selected], ratios[selected], show_errors=False)
    lo, hi = np.min(means), np.max(means)
    pad = .11 * (hi - lo)
    zoom.set_ylim(lo - pad, hi + pad)
    zoom.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    zoom.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    zoom.set_xscale('log')
    zoom.set_xlim(.18, 1.10)
    zoom.set_xticks([.2, .4, 1.], labels=['20', '40', '100'])
    zoom.xaxis.set_minor_locator(NullLocator())
    zoom.tick_params(labelsize=6, length=2, width=.5, pad=1.5)
    zoom.grid(axis='y', color='#D9D9D9', lw=.4, alpha=.55)


def original_figure(main,neuronal,plt,sis,cur,old,joint_sis,joint_neur,ablation,indices, *, panel_labels='abcd'):
    fig=plt.figure(figsize=(9.15,6.15))
    outer=fig.add_gridspec(2,2,left=.076,right=.986,bottom=.135,top=.830,hspace=.37,wspace=.27)
    ax_sis=fig.add_subplot(outer[0,0])
    sis_detail=outer[0,1].subgridspec(2,1,height_ratios=(2.55,1),hspace=.22)
    ax_sis_knn=fig.add_subplot(sis_detail[0])
    ax_prediction=fig.add_subplot(sis_detail[1],sharex=ax_sis_knn)
    ax_neur=fig.add_subplot(outer[1,0])
    ax_neur_knn=fig.add_subplot(outer[1,1])

    main.plot_all_methods(ax_sis,sis,'SIS · supervised methods')
    if ax_sis.get_legend() is not None:
        ax_sis.get_legend().remove()
    neuron_comparison(ax_neur,cur,old,joint_neur,neuronal)
    sis_range=[float(y) for method,stem in [('mlp','frozen'),('knn','knn'),('resinf','Resinf')]
               for edge in ('min','max') for y in sis[method][f'{stem}_{edge}_f1']]
    sis_range.extend(sis['knn']['baser_mean_f1'])
    neur_range=np.concatenate([np.ravel(neuronal.score_matrix(cur,'mlp')),
                               np.ravel(neuronal.score_matrix(old,'resinf')),
                               joint_neur.ravel(),[cur['gbb_f1']]])
    for axis,values in [(ax_sis,sis_range),(ax_neur,neur_range)]:
        axis.set_ylabel('Weighted F1')
        main._finish_ratio_axis(axis,xlabel=False)
        axis.set_xlabel('')
        fit_y(axis,values)

    bounds={}
    for task,axis,values,roles,title in [
        ('sis_binary',ax_sis_knn,joint_sis,('reconstruction','untrained'),'SIS · Pretraining objective ablation'),
        ('neuronal_three_class',ax_neur_knn,joint_neur,ABLATION_ROLES,'Neuronal · Pretraining objective ablation')]:
        other=ablation_curves(axis,ablation,indices,task,roles,quiet_errors=True)
        draw_joint(axis,values)
        bounds[task]=fit_y(axis,[*other,*values.ravel()])
        main._finish_ratio_axis(axis,xlabel=False)
        axis.set_title(title,loc='left',fontweight='semibold')
        high_label_zoom(axis,values,ablation,task)
    prediction=ablation_curves(ax_prediction,ablation,indices,'sis_binary',('prediction',),quiet_errors=True)
    bounds['sis_prediction_only']=fit_y(ax_prediction,prediction,ticks=3)
    main._finish_ratio_axis(ax_prediction,xlabel=False)
    ax_sis_knn.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
    for axis,letter in zip((ax_sis,ax_sis_knn,ax_neur,ax_neur_knn), panel_labels):
        main.add_panel_label(axis,letter)

    for axis,x,order in [
        (ax_neur,.267,('PRISM-MLP','KNN','ResInf','GBB')),
        (ax_neur_knn,.755,('Joint',*(val[0] for val in ABLATION_ROLES.values())))]:
        handles,labels=axis.get_legend_handles_labels()
        by_label=dict(zip(labels,handles))
        fig.legend([by_label[label] for label in order],order,ncol=2,fontsize=6.8,loc='upper center',
                   bbox_to_anchor=(x,.987),columnspacing=1.25,handlelength=1.7)
    fig.supxlabel('Labeled training data (%)',y=.056,fontsize=8)
    return fig,bounds
def save(fig, number):
    STAGE.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(STAGE / f'FigS{number}.{ext}', dpi=600, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def legend_row(fig, slot, source):
    axis = fig.add_subplot(slot)
    axis.set_axis_off()
    handles, labels = source.get_legend_handles_labels()
    axis.legend(handles, labels, loc='center', ncol=len(handles), frameon=False)


def knn(frames):
    rp.set_nature_style()
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    fig = plt.figure(figsize=(7.2, 5.25), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=(.11, 1, 1))
    for i, (task, title) in enumerate([
        ('sis_binary', 'SIS dynamics'),
        ('neuronal_three_class', 'Neuronal dynamics')]):
        frame = frames[task]
        left = fig.add_subplot(grid[i + 1, 0])
        right = fig.add_subplot(grid[i + 1, 1])
        rp.plot_knn_vs_gbb(left, frame, title, show_legend=False)
        rp.plot_improvement(right, frame)
        rp.add_panel_label(left, 'AB'[i])
        if i == 0:
            legend_row(fig, grid[0, :], left)
    save(fig, 11)


def binary(frames):
    frame = frames['knn']
    frame['improvement_mean'] = frame.knn_mean_f1 - frame.baser_mean_f1
    rp.set_nature_style()
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    fig = plt.figure(figsize=(7.2, 5.2), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=(.11, 1.05, 1))
    top, left, right = (fig.add_subplot(slot) for slot in [grid[1, :], grid[2, 0], grid[2, 1]])
    rp.plot_all_methods(top, frames, 'Neuronal dynamics', show_legend=False)
    legend_row(fig, grid[0, :], top)
    rp.plot_knn_vs_gbb(left, frame, 'KNN vs GBB', show_legend=False)
    rp.plot_improvement(right, frame)
    rp.add_panel_label(top, 'A')
    rp.add_panel_label(left, 'B', y=1.105)
    save(fig, 12)
def summarize(trials, stem, gbb):
    values = np.asarray(trials, dtype=float)
    if values.shape==(10,3):
        return pd.DataFrame({"data_ratio":RATIOS,"baser_mean_f1":gbb,**{f"{stem}_{op}_f1":col for op,col in zip(("min","mean","max"),values.T)}})
    if values.shape != (10, 10) or not np.isfinite(values).all():
        raise ValueError("Expected ten finite test scores for each of the ten labeled-data fractions")
    frame = pd.DataFrame({"data_ratio": RATIOS, "baser_mean_f1": gbb,
                          f"{stem}_min_f1": values.min(axis=1),
                          f"{stem}_mean_f1": values.mean(axis=1),
                          f"{stem}_max_f1": values.max(axis=1)})
    if stem == "knn":
        frame["improvement_mean"] = frame.knn_mean_f1 - gbb
    return frame


def score_matrix(entry,method):
    return entry[method]


def matrix(index,task,method):
    return index[task,method]


def plot(target,tables,dest):
    global STAGE
    STAGE=dest
    def frames(dyn,task):
        z=tables[dyn]
        return {key:summarize(z[task+'/'+key],name,float(z[task+'/gbb']))
                for key,name in [('knn','knn'),('mlp','frozen'),('resinf','Resinf')]}
    if target=='FigS12':
        return binary(frames('Neuronal','binary'))
    sis=frames('SIS','binary')
    tasks=('sis_binary','neuronal_three_class')
    if target=='FigS11':
        return knn({tasks[0]:sis['knn'],tasks[1]:frames('Neuronal','three_class')['knn']})
    indices={}
    for name,dyn,task in [(tasks[0],'SIS','binary'),(tasks[1],'Neuronal','three_class')]:
        for method in ['knn','heuristics',*ABLATION_ROLES]:
            indices[name,method]=tables[dyn][task+'/'+method]
    cur={key:tables['Neuronal']['three_class/'+key]for key in ('mlp','resinf')}
    cur['gbb_f1']=float(tables['Neuronal']['three_class/gbb'])
    vectors=[indices[t,'knn'] for t in tasks]
    arrays={t:indices[t,'heuristics'] for t in tasks}
    rp.set_nature_style()
    plt.rcParams['font.family']='DejaVu Sans'
    fig,_=original_figure(rp,sys.modules[__name__],plt,sis,cur,cur,*vectors,indices,indices,panel_labels="ABCD")
    for ax,task in zip([fig.axes[0],fig.axes[3]],tasks):
        assert 'supervised methods' in ax.get_title(loc='left')
        lower,upper=ax.get_ylim()
        arr=arrays[task];avg=arr.mean(1)
        ax.errorbar(RATIOS,avg,yerr=[avg-arr.min(1),arr.max(1)-avg],label='KNN (heuristic indicators)',color='#A02D70',linestyle='--',marker='s',markersize=3,markeredgewidth=.4,markeredgecolor='white',lw=1.2,elinewidth=.7,capsize=2,zorder=4)
        ax.set_ylim(min(lower,arr.min()-.012),max(upper,arr.max()+.012))
    fig.legends[0].remove()
    h,l=fig.axes[3].get_legend_handles_labels()
    order=['PRISM-MLP','KNN','KNN (heuristic indicators)','ResInf','GBB']
    fig.legend([dict(zip(l,h))[k] for k in order],order,ncol=3,fontsize=6.8,loc='upper center',bbox_to_anchor=(.267,.987),columnspacing=1,handlelength=1.7)
    fig.savefig(dest / 'Fig7.png', dpi=300, facecolor='white')
    fig.savefig(dest / 'Fig7.pdf', dpi=300, facecolor='white', metadata={'CreationDate': None})
