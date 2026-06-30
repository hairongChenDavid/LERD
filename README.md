# LERD

LERD (Latent Event-Relational Dynamics) is a PyTorch implementation of an end-to-end Bayesian electrophysiological neural dynamical system for neurodegenerative classification from multichannel EEG. The model is designed to infer latent neural events and their evolving inter-channel relational structure directly from observed EEG signals, without requiring event-time or interaction annotations. It combines continuous-time event inference, stochastic event generation, graph-based relational modeling, and electrophysiology-inspired priors to produce both classification predictions and physiology-aligned latent summaries of brain dynamics.

This is a minimal open-source release. It includes only the core model, training entry point, and data loader. 

## Paper

**LERD: Latent Event-Relational Dynamics for Neurodegenerative Classification**

## Citation

If you find this code useful, please cite:

```bibtex
@inproceedings{
feng2026lerd,
title={{LERD}: Latent Event-Relational Dynamics for Neurodegenerative Classification},
author={Yicheng Feng and Hairong Chen and Ziyu Jia and Samir Bhatt and Hengguan Huang},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=B5DAV1EA8Z}
}
```

## Contents

- `main.py`: cross-subject EEG classification training.
- `model/`: LERD model and core modules.
- `utils/dataloader.py`: loader for cached EEG `.npy` segments and `participants.tsv`.
- `requirements.txt`: minimal runtime dependencies.

## Data Format

The dataset is not included. `main.py` expects:

1. A cache directory containing one `.npy` file per participant.
2. A `participants.tsv` file with:
   - `participant_id`: matching each `.npy` filename without extension.
   - `Group`: label code. The default mapping in `utils/dataloader.py` is `C -> 0`, `A -> 1`, `F -> 2`.

Each `.npy` file should load as:

```text
[n_segments, 1, 19, 1000]
```

## Installation

```bash
conda create -n lerd python=3.11
conda activate lerd
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA/CPU environment if the default package is not appropriate.

## Training

Run from the repository root:

```bash
python main.py \
  --cache_dir /path/to/cache_npy \
  --tsv /path/to/participants.tsv \
  --output_dir runs/lerd
```

Checkpoints are written to `runs/lerd/ckpt/`, and summary results are written to `runs/lerd/lerd_cross_subject_results.pt`.
