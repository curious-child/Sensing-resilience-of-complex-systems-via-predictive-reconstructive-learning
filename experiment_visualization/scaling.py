import pandas as pd

COLORS = dict(knn="#2166AC", mlp="#67A9CF", resinf="#D6604D", gbb="#555555")
LABELS = dict(knn="PRISM-KNN (GPU + CPU)", mlp="PRISM-MLP (GPU)",
              resinf="ResInf (GPU)", gbb="GBB (CPU)")
def plot_summary(summary, output, panel_labels=('a','b','c'), *, config=None, test_only=False, complete=True):
    from experiment_visualization.figure_output import prepare_matplotlib, figure_directory
    prepare_matplotlib()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = figure_directory(output)
    if summary.empty:
        raise ValueError("No valid measurements to plot")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "axes.labelsize": 7, "axes.titlesize": 8, "legend.fontsize": 6,
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    if config is None:
        if summary.training_ratio.nunique()!=1 or summary.device.nunique()!=1:
            raise ValueError("The saved scaling table must use one labeled fraction and device")
        config = {"training_ratio": float(summary.training_ratio.iloc[0]), "device": str(summary.device.iloc[0])}
    ratio = config.get("training_ratio")
    for topology in ("ER_SF",):
        rows = summary
        if rows.empty:
            continue
        sizes = sorted(rows.n.unique())
        fig = plt.figure(figsize=(7.20, 3.25), layout="constrained")
        grid = fig.add_gridspec(2, 3, width_ratios=[1, 1.12, 1])
        a, cpu, gpu, c = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[:, 2])
        handles = []
        for method in COLORS:
            data = rows[rows.method == method]
            if data.empty:
                continue
            data = data.set_index("n").reindex(sizes)
            style = dict(color=COLORS[method], marker="o", markersize=3, linewidth=1)
            label = LABELS[method]
            if config["device"] == "cpu":
                label = label.replace("GPU + CPU", "CPU test").replace("GPU", "CPU test")
            handle, = a.plot([], [], label=label, **style)
            handles.append(handle)
            for ax, mean, spread in ((a, "time_ms_mean", "time_ms_std"), (c, "f1_weighted_mean", "f1_weighted_std")):
                if mean in data and data[mean].notna().any():
                    ax.errorbar(sizes, data[mean], yerr=data.get(spread, pd.Series(0., index=data.index)).fillna(0), capsize=2, **style)
            for ax, field in ((cpu, "cpu_peak_rss_sampled_bytes"), (gpu, "gpu_peak_allocated_bytes")):
                if field + "_mean" in data and data[field + "_mean"].notna().any():
                    ax.errorbar(sizes, data[field + "_mean"] / 2**20,
                                yerr=data[field + "_std"].fillna(0) / 2**20, capsize=2, **style)
        a.set(xscale="log", yscale="log", xlabel="Number of nodes, N", ylabel="Full inference time (ms)")
        cpu.set(xscale="log", ylabel="CPU RSS peak (MiB)", ylim=(0, None))
        gpu.set(xscale="log", xlabel="Number of nodes, N", ylabel="GPU allocated peak (MiB)", ylim=(0, None))
        c.set(xscale="log", xlabel="Number of nodes, N", ylabel="F1-score", ylim=(-0.02, 1.04))
        for ax, letter in zip((a, cpu, c), panel_labels, strict=True):
            ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
        for ax in (a, cpu, gpu, c):
            ax.grid(alpha=0.15, linewidth=0.5)
            if len(sizes) <= 8:
                ax.set_xticks(sizes, labels=[str(n) for n in sizes])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for ax in (cpu, gpu):
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        if "gpu_peak_allocated_bytes_mean" not in rows or rows.gpu_peak_allocated_bytes_mean.isna().all():
            gpu.text(.5, .5, "No GPU measurement", ha="center", transform=gpu.transAxes)
        title = "SIS dynamics"
        if ratio is not None:
            title += f" | {ratio:.1%} labeled training data"
        if test_only:
            title += " | TEST ONLY — not manuscript results"
        if not complete:
            title += " | PARTIAL RUN"
        fig.suptitle(title, fontsize=9)
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
        for extension in ("pdf", "png"):
            fig.savefig(output / f"FigS13.{extension}", dpi=300)
        plt.close(fig)
