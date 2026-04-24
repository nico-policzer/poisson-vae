## Overview
# TODO: update
This repo contains the PyTorch implementation for project "Interpretable Neural Decoding with KAN".

Refer to `https://transferlab.ai/trainings/beyond-jupyter/` for principles of ML codebase design and management.

## Installation

Create a python conda environment and install the dependencies.
Using python 3.10.18
Create conda env

```
conda env create -f environment.yaml
```

To install further packages, use pip.

## Nico Compute-CAN Login

ssh npoliczr@trillium-gpu.scinet.utoronto.ca
cd ~/links/projects/rrg-xintang/npoliczr

# Basic Pipeline

# Neural Latents Benchmark Dataset

Run the following commands to:

## Install Dandi & Downdload datasets in datasets/nlb_datasets directory

```
pip install "dandi>=0.60.0"
cd datasets/nlb_datasets
dandi download DANDI:000128/0.220113.0400
dandi download DANDI:000129/0.241017.1444
dandi download DANDI:000140/0.220113.0408
```

See more information about NLB datasets here:
https://neurallatents.github.io/datasets

## Training Loop

`conda activate neurkan`

## Train KAN model

`python scripts/train.py ./configs/mc_maze/mlp.yaml`

## To view training/validation loss curves:

`tensorboard --logdir=./logs`

## Evaluate Decoding Accuracy

`python scripts/eval_decoding.py ./configs/mc_maze/mlp.yaml`

## Perform attribution

This will attribute the network, giving scalar attribution scores for each neuron, for each behaviour. It will plot these in logs/mc_maze_small.../visualizations/, and save the scores in results for further analysis/validation.
`python scripts/attribution/attribute.py ./configs/mc_maze_small/kan.yaml`

## Developer Guide:

### Project Structure:

```
interpreterable-neural-latents/
├─ README.md — Project overview, setup, and usage.
├─ requirements.txt — Python dependencies.
├─ LICENSE — MIT license.
├─ configs — Experiment YAMLs grouped by dataset.
│  ├─ mc_maze — KAN/MLP config variants for mc_maze.
│  ├─ mc_maze_small — Configs for small mc_maze variant.
│  └─ mc_rtt — Configs for mc_rtt dataset.
├─ scripts — Entrypoints for training and evaluation.
│  ├─ train.py — Training loop with checkpointing and logging.
│  └─ eval_decoding.py — Decoding evaluation (WIP).
├─ src — Core library code used by scripts.
│  ├─ utils.py — Config loading, log dirs, model/datamodule builders, checkpoints.
│  ├─ data — Dataset interfaces and helpers.
│  │  ├─ dataset.py — NLBDataset loader for NLB-style HDF5 splits.
│  │  └─ data_helpers.py — Auxiliary data utilities for preprocessing.
│  ├─ models — Model definitions and components.
│  │  ├─ NeurKAN.py — KAN-based encoder/decoder and optional reconstruction branch.
│  │  ├─ NeurKANComponents.py — KanEncoder/KanDecoder building blocks.
│  │  └─ fastkan/ — Optimized KAN variant.
│  └─ modules — PyTorch Lightning modules.
│     ├─ NeurKANModule.py — Training logic, loss logging, regularization.
│     └─ DataModule.py — LightningDataModule for NLB datasets (train/val/test).
├─ datasets — Raw datasets and NLB downloads.
├─ loaded_datasets — Preprocessed HDF5 inputs for training/validation/test.
├─ logs — Training outputs and Lightning logs/checkpoints.
├─ visualizations — Plotting helpers for results.
│  ├─ visualize_reconstruction.py — Reconstruction result plots.
│  └─ clustering_rasterplot.py — Raster plot for clustering outputs.
├─ clustering — Clustering utilities and experiments.
│  ├─ clustering.py — Clustering orchestration/helpers.
│  └─ kmeans.py — KMeans utility functions.
└─ old_code — Legacy scripts/models kept for reference.
```

Anything that you want to run should be in `scripts`.
If there is any more complex computation that needs to be done, decompose the reusable parts into a package and create a new module under src.
Model and data logic are all in `src`, configs go in `configs`.
Results and visualizations should be saved using `get_result_filepath` and `get_visualization_filepath` respectively, in `src/utils`.
Note, any new scripts you add will need

```
import os, sys
current_dir = os.getcwd()
sys.path.append(current_dir)
```

At the top, to correctly access the self made packages.

## License

This repository is released under the MIT license. See [LICENSE](LICENSE) for additional details.
