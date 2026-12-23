"""Run from the project root with python -m experiment_visualization.reproduce_publication all"""
import argparse
from pathlib import Path
import gc
from .figure_output import FIGURES as OUTPUT, prepare_matplotlib
from experiment_process.cache import ensure, DATA, DYNAMICS
prepare_matplotlib()
import matplotlib as mpl

import matplotlib.pyplot as plt
import numpy as np

FIGURES = tuple(f"Fig{i}" for i in range(1,10)) + tuple(f"FigS{i}" for i in range(1,14))
CURVES = {"Fig5":("SIS","random"), "FigS6":("SIS","degree"),
          "FigS7":("Neuronal","random"),"FigS8":("Neuronal","degree")}


def draw(target, cache_only):
    def tables(name, dynamics=DYNAMICS):
        return {d:ensure(name,d,cache_only) for d in dynamics}
    dest=OUTPUT/target
    if target in ("Fig1","Fig2"):
        import pypdfium2 as pdfium
        if target=="Fig1":
            from experiment_process.sis_six_node_example import calculate
            cases, information = calculate()
            assert [r[-1] for r in cases] == [0,0,1,0,1,1]
            assert [round(v,3) for v in information.values()] == [.082,.667,1.]
        filename="six_nodes.pdf" if target=="Fig1" else "framework.pdf"
        body=(Path(__file__).parent/"artwork"/filename).read_bytes()
        with pdfium.PdfDocument(body) as doc:
            doc[0].render(scale=3).to_pil().save(dest.with_suffix(".png"))
        dest.with_suffix(".pdf").write_bytes(body)
    elif target in ("Fig3","Fig4","FigS1","FigS2","FigS3","FigS4","FigS5"):
        from . import paths
        data={}
        if target=="FigS1":
            data=tables("training_comparison",("SIS",))
        elif target!="FigS2":
            key="training_comparison" if target in ("Fig3","FigS3") else "training_objectives"
            data=tables(key)
        paths.plot(target,data,OUTPUT)
    elif target in CURVES:
        from . import baselines
        d,a=CURVES[target]
        baselines.plot(d,a,ensure("baseline_indicators",d,cache_only),dest)
    elif target in ("Fig6","FigS9","FigS10"):
        from . import coverage
        coverage.set_style()
        coverage.plot(target,tables("path_coverage"),OUTPUT)
    elif target in ("Fig7","FigS11","FigS12"):
        from . import classification
        data=tables("resilience_classification",("Neuronal",) if target=="FigS12" else DYNAMICS)
        classification.plot(target,data,OUTPUT)
    elif target=="Fig8":
        from .projection import create_two_panel_figure
        sources=[]
        for d,z in tables("representation_tsne").items():
            with np.load(DATA/d/'supervised_train.npz') as inputs:
                y=inputs['binary_y' if d=='SIS' else 'three_class_y']
                sources.append(dict(tsne_2d=z["coordinates"],labels=y))
        fig=create_two_panel_figure(sources,publication=True)
        for ext in ("pdf","png"):
            fig.savefig(dest.with_suffix("."+ext),dpi=600,bbox_inches="tight",pad_inches=.03)
    elif target=="Fig9":
        from .transition import plot
        plot(tables("transition_prediction"),dest)
    elif target=="FigS13":
        from .scaling import plot_summary
        import pandas as pd
        frame=pd.DataFrame(ensure("scaling","SIS",cache_only))
        plot_summary(frame,OUTPUT,panel_labels="ABC",config={"training_ratio":.1,"device":"cuda:1"})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets",nargs="+",choices=("all",*FIGURES))
    parser.add_argument("--cache-only",action="store_true",help="Stop on a missing or incompatible result.")
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    requested = FIGURES if "all" in args.targets else tuple(dict.fromkeys(args.targets))
    # Render the high-DPI constrained layout with a fresh font cache. Previously
    # rendered path panels can shift text by a pixel in Matplotlib 3.7.
    for target in sorted(requested, key=lambda name: name != "FigS12"):
        print("Rendering",target,flush=True)
        with mpl.rc_context():
            draw(target,args.cache_only)
            plt.close("all")
        gc.collect()


if __name__=="__main__":
    main()
