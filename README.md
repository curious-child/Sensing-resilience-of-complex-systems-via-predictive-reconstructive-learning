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

### Data downloads

The GitHub repository includes the model weights and cached results. Download only the additional data needed for your task.

| Task | Additional Zenodo archives | Total download |
| --- | --- | ---: |
| Reproduce all 22 figures from cached results | None | 0 GB |
| Recompute results along structural perturbation paths | `PRISM-SIS-paths.zip` and `PRISM-Neuronal-paths.zip` | 3.56 GB |
| Recompute resilience classification and t-SNE | `PRISM-classification.zip` | 0.30 GB |
| Recompute both sets of results with the supplied models | All three archives above | 3.86 GB |
| Train all models from scratch for both dynamical systems | The same three archives plus `PRISM-SIS-pretraining.zip` and `PRISM-Neuronal-pretraining.zip` | 36.47 GB |

Extract the archives into the repository root, merging the `dataset/` directories. Each pretraining archive includes the fine-tuning data. Leave the inner `snapshots.zip` files intact. You can also leave `PRISM-SIS-pretraining.zip` beside `train.py` and read it directly without extracting it.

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

### Train from scratch

Run a small CPU check of pretraining, fine-tuning, supervised learning and transductive learning.

```bash
python -B train.py all --dynamics SIS --smoke --from-scratch
python -B train.py all --dynamics Neuronal --smoke --from-scratch
```

The check writes to `smoke/`. Omit `--smoke` for full training in `retrained/`. Omit `--from-scratch` to reuse matching checkpoints. Run `python -B train.py --help` for individual stages.

To evaluate the retrained models, set `PRISM_RUN=retrained` and run the figure commands without `--cache-only`. Unset `PRISM_RUN` to use the supplied results again.

The original SIS pretraining trajectory draws and the initial random state for transductive learning were not archived. New runs use fixed seeds in `configs/training.yaml`. Use the cached results for an exact match to the figures.

## 4. Repository structure

### Directory structure

| Directory | Description |
| --- | --- |
| `configs/` | Model architectures and training settings |
| `dataset/` | Network data, node trajectories and dynamical simulations |
| `models/` | Model architectures and loss functions |
| `pretrained_models/` | Pretrained and fine-tuned models and classifiers |
| `experiment_process/` | Training, experimental procedures and model inference |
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

The published figures use the original measurements for transductive learning, baseline indicators and hardware performance. Fig. S13 reports the original hardware benchmark even when other models are retrained. The framework diagram is provided as vector artwork.
