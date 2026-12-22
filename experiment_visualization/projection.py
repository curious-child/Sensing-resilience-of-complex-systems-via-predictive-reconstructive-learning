import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
SIS_LABELS = {0: "Non-resilient", 1: "Resilient"}
NEURONAL_LABELS = {
    0: "Non-resilient (unactivated state)",
    1: "Non-resilient (alternative states)",
    2: "Resilient (activated state)",
}
COLORS = {0: "#969696", 1: "#3569A8", 2: "#C43E4F"}
SIS_COLORS = {0: COLORS[1], 1: COLORS[2]}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.0,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.2,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.fontsize": 5.2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _scatter_order(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    order = np.arange(len(labels))
    np.random.default_rng(seed).shuffle(order)
    return order


def _style_2d(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(direction="out", pad=1.5)
    axis.grid(False)
    axis.set_xlabel("t-SNE dimension 1", labelpad=2)
    axis.set_ylabel("t-SNE dimension 2", labelpad=2)
    axis.margins(0.04)


def _draw_2d(
    axis,
    projection: np.ndarray,
    labels: np.ndarray,
    label_names: dict[int, str],
    colors: dict[int, str],
) -> None:
    order = _scatter_order(labels)
    for label, name in label_names.items():
        selected = order[labels[order] == label]
        axis.scatter(
            projection[selected, 0],
            projection[selected, 1],
            s=7.0,
            color=colors[label],
            alpha=0.62,
            edgecolors="white",
            linewidths=0.18,
            rasterized=True,
            label=name,
        )
    _style_2d(axis)


def _panel_label(axis, label: str, *, x: float = -0.12, y: float = 1.04) -> None:
    text_method = axis.text2D if hasattr(axis, "text2D") else axis.text
    text_method(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def create_two_panel_figure(sources, *, publication=False):
    """Manuscript Figure 8: SIS 2D (a), Neuronal 2D (b), no 3D panels."""
    configure_style()
    if publication:
        plt.rcParams['font.family'] = 'DejaVu Sans'
    sis,neuronal=sources
    figure=plt.figure(figsize=(7.2,3.15),constrained_layout=False)
    grid=figure.add_gridspec(2,2,left=.065,right=.98,bottom=.15,top=.98,
        height_ratios=(.14,1.),wspace=.22,hspace=.16)
    for column,(title,names,colors) in enumerate((("SIS",SIS_LABELS,SIS_COLORS),
            ("Neuronal",{0:"Unactivated",1:"Alternative",2:"Activated"},COLORS))):
        axis=figure.add_subplot(grid[0,column]);axis.set_axis_off()
        handles=[Line2D([0],[0],linestyle="none",marker="o",markersize=3.8,
            markerfacecolor=colors[label],markeredgecolor="none",alpha=.75,label=name)
            for label,name in names.items()]
        axis.legend(handles=handles,title=None if publication else title,title_fontsize=5.5,loc="center",
            ncol=len(handles),handletextpad=.35,columnspacing=1.,fontsize=5.2)
    a,b=(figure.add_subplot(grid[1,i]) for i in (0,1))
    _draw_2d(a,sis["tsne_2d"],sis["labels"],SIS_LABELS,SIS_COLORS)
    _draw_2d(b,neuronal["tsne_2d"],neuronal["labels"],NEURONAL_LABELS,COLORS)
    a.set_title("SIS dynamics",fontweight="bold",pad=4)
    b.set_title("Neuronal dynamics (2D)",fontweight="bold",pad=4)
    if publication:
        for points in b.collections:
            points.set_sizes([4.0])
            points.set_linewidths([0.14])
    for axis,label in zip((a,b), "AB" if publication else "ab"):
        _panel_label(axis,label,x=-.12,y=1.025)
    return figure
