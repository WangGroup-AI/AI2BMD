<p align="center">
  <img src="./code/logo.png" alt="ViSNet-PIMA" width="100%">
</p>

<h1 align="center">
  Enhancing long-range interaction modeling for <i>ab initio</i> biomolecular calculations and simulations with ViSNet-PIMA
</h1>

<p align="center">
  <a><img src="https://img.shields.io/badge/License-MIT-green"></a>
  <a><img src="https://img.shields.io/github/last-commit/WangGroup-AI/AI2BMD"></a>
  <a><img src="https://img.shields.io/badge/Python-3.11-red"></a>
</p>

## Overview

ViSNet-PIMA (**ViSNet** with **P**hysics-**I**nformed **M**ultipole **A**ggregator) combines ViSNet with multipole expansion to model short-range and long-range molecular interactions and predict molecular energies and forces.

<img src="./code/PIMA_arch.png" alt="ViSNet-PIMA architecture" width="100%">

AI<sup>2</sup>BMD-PIMA integrates ViSNet-PIMA into AI<sup>2</sup>BMD for biomolecular simulations. It transfers local fragment representations, pretrains non-local interactions on molecular mechanics data, and finetunes the model using DFT data.

<img src="./code/AI2BMD-PIMA_arch.png" alt="AI2BMD-PIMA architecture" width="100%">

## Requirements

The reference environment uses Python 3.11, PyTorch 2.8.0 with CUDA 12.8, PyTorch Lightning 2.6.6, PyTorch Geometric 2.8.0, `mlip 0.1.2`, and `jax[cuda12] 0.4.33`. Install the dependencies needed for the component you intend to use, with a compatible CUDA environment for GPU workloads.

Model checkpoints and included binary data are tracked with Git LFS. After cloning the repository, download these files with:

```bash
git lfs install
git lfs pull
```

## Repository Structure

| Directory | Contents |
|---|---|
| [`code/AI2BMD-PIMA_train`](./code/AI2BMD-PIMA_train/) | Model training and finetuning |
| [`code/AI2BMD-PIMA_simulation`](./code/AI2BMD-PIMA_simulation/) | Biomolecular calculations and molecular dynamics simulation |
| [`code/ViSNet-PIMA_torch`](./code/ViSNet-PIMA_torch/) | PyTorch implementation, dataset loaders, and training configurations |
| [`code/ViSNet-PIMA_jax`](./code/ViSNet-PIMA_jax/) | JAX implementation |
| [`data`](./data/) | Datasets and model checkpoints |

## Usage

Download public datasets separately and prepare them in the format expected by the dataset loaders. Set the dataset type, model settings, and training parameters in a YAML configuration file.

Run commands from the repository root. In the templates below, `*` is a placeholder for your molecule, configuration, or model name. Replace each placeholder with a single concrete path before running; it does not indicate a batch of files.

### Training

```bash
CUDA_VISIBLE_DEVICES=0 python code/ViSNet-PIMA_torch/train.py \
  --conf 'path/to/*.yml' \
  --dataset-root 'data/*' \
  --log-dir 'runs/*' \
  --task train
```

`--conf` selects the configuration file, `--dataset-root` specifies the dataset directory, and `--log-dir` sets the training directory.

For AI<sup>2</sup>BMD-PIMA training and finetuning, use `code/AI2BMD-PIMA_train/train.py` as the entry point. To initialize from a checkpoint, add `--load-model 'path/to/*.ckpt'` after `--conf` and before the dataset and training-directory overrides. Use the corresponding entry point's `--help` option to view all available arguments.

### Molecular Dynamics

```bash
CUDA_VISIBLE_DEVICES=0 python code/AI2BMD-PIMA_simulation/src/main.py \
  --prot-file 'path/to/*.pdb' \
  --ckpt-path 'path/to/checkpoints' \
  --base-dir 'runs/*'
```

Set the protein input with `--prot-file`, the model checkpoint directory with `--ckpt-path`, and the simulation working directory with `--base-dir`. Adjust the solvent model, temperature, timestep, and number of simulation steps for your system. Available options are defined in [`arguments.py`](./code/AI2BMD-PIMA_simulation/src/AIMD/arguments.py).

## License

This project is licensed under the terms of the [`MIT License`](./LICENSE).
