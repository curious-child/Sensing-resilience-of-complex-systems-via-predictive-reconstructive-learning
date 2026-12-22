# PRISM

## 1. Introduction

This repository provides the code, datasets and pretrained models for the paper *Sensing resilience of complex systems via predictive-reconstructive learning*.

PRISM jointly learns time-series prediction and network reconstruction without resilience labels during pretraining. The learned representations support resilience tracking, resilience classification, transition type identification and critical-point prediction.

## 2. Installation

We recommend Python 3.10. Install the required packages using the following command.

```bash
pip install -r requirements.txt
```

A GPU is recommended for model inference. All figures can be reproduced from the provided results without a GPU.

The original t-SNE projection in Fig. 8 used scikit-learn 1.7.0 with two threads. Use the provided coordinates for an exact match. The default environment uses scikit-learn 1.3.0 for scoring.

## 3. Reproducing the experiments

### Reproduce all figures

Run the following command from the project root to reproduce all nine main figures and thirteen supplementary figures using the provided results.

```bash
python -B -m experiment_visualization.reproduce_publication all --cache-only
```

### Reproduce individual figures

Individual figures can be reproduced by specifying their figure numbers.

```bash
python -B -m experiment_visualization.reproduce_publication Fig3 Fig9 FigS13 --cache-only
```

### Run experiments

Omit `--cache-only` to compute missing results or recompute results when the experimental settings or model weights change.
If you replace input data or modify the calculation code, move the affected results out of `experiment_results/` before rerunning.

```bash
python -B -m experiment_visualization.reproduce_publication Fig3
```

Individual experiments can also be run separately for SIS or neuronal dynamics.

```bash
python -B -m experiment_process.cache training_objectives SIS
python -B -m experiment_process.cache path_coverage Neuronal
```

Experimental results are saved in `experiment_results/`, and figures are saved in `experiment_figure/` in both PNG and PDF formats.

## 4. Repository structure

### Directory structure

| Directory | Description |
| --- | --- |
| `configs/` | Model configurations |
| `dataset/` | Network data, node trajectories and dynamical simulations |
| `models/` | Model architectures and loss functions |
| `pretrained_models/` | Pretrained and fine-tuned models and classifiers |
| `experiment_process/` | Experimental procedures and model inference |
| `experiment_results/` | Cached experimental results |
| `experiment_visualization/` | Figure preparation and visualization |
| `experiment_figure/` | Generated figures |

### Experiments and figures

| Figures | Experiment |
| --- | --- |
| Fig. 1 | Six-node SIS example |
| Fig. 2 | PRISM framework |
| Fig. 3, Figs. S1 and S3 | Training settings and fine-tuning |
| Fig. 4, Figs. S4 and S5 | Training objectives and variance decomposition |
| Fig. 5, Figs. S6–S8 | Comparison with baseline indicators |
| Fig. 6, Figs. S9 and S10 | Path coverage near critical points |
| Fig. 7, Figs. S11–S12 | Resilience classification |
| Fig. 8 | Visualization of the latent manifold |
| Fig. 9 | Transition type identification and critical-point prediction |
| Fig. S2 | Transductive learning |
| Fig. S13 | Resilience classification across network sizes |

The package uses the original measurements for transductive learning, baseline indicators and hardware performance. The framework diagram is provided as vector artwork.
