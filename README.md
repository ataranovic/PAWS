# PAWS: Preference Learning with Advantage-Weighted Segments

**Accepted at ICML 2026**

**Paper website:** [https://ataranovic.github.io/PAWS-webpage/](https://ataranovic.github.io/PAWS-webpage/)

**arXiv:** [https://arxiv.org/abs/2606.11982](https://arxiv.org/abs/2606.11982)

## Abstract

Preference-based reinforcement learning (PbRL) learns policies from human trajectory-level comparisons, avoiding explicit reward design and expert demonstrations. Existing methods typically train utility functions on trajectory or segment-level preferences while relying on per-step utility estimates during policy optimization. This training and inference mismatch induces a distribution shift that severely degrades temporal credit assignment and limits policy learning. We analyze this issue and propose Preference Learning with Advantage-Weighted Segments (PAWS), a segment-based preference learning method that performs policy updates directly using segment-level advantage functions. By aligning utility training with policy optimization, PAWS preserves trajectory-level preference information and avoids unreliable per-step learning signals. Experiments on simulated robotic manipulation and locomotion tasks demonstrate that PAWS consistently outperforms existing PbRL approaches, highlighting the importance of distribution-consistent preference learning.

## Installation

The code was tested with Python 3.10 and MuJoCo. Create the Conda environment from
the provided specification:

```bash
conda env create -f environment.yml
conda activate paws
```

This installs PyTorch, Hydra, Weights & Biases, and [Metaworld](https://github.com/Farama-Foundation/Metaworld)
(v2.0.0), which requires a working MuJoCo installation.

## Usage

Training is driven by [Hydra](https://hydra.cc/); the main config is
`config/experiments_paws.yaml`, which composes the sub-configs under `config/`.

```bash
# Train PAWS with the default configuration (uses W&B logging and a CUDA device)
python training.py

# Run without Weights & Biases (console logging only)
python training.py logger_cfg=printer

# Run on CPU
python training.py device=cpu

# Override any config value from the command line, e.g. seed and training steps
python training.py seed=1 num_train_steps=100000
```

By default the run logs to Weights & Biases (`logger_cfg=wandb`) and uses `device=cuda:0`.
Log in with `wandb login` beforehand, or switch to `logger_cfg=printer` to disable W&B.

## Code Structure

```
PAWS/
├── training.py           # Main entry point (Hydra app, orchestrates training loop)
├── environment.yml       # Conda environment
├── alg/
│   ├── policy/           # Policy network and advantage-weighted updates
│   ├── reward/           # Preference-based advantage function (MLP & Transformer)
│   ├── teacher/          # Feedback collection from segments
│   ├── buffer/           # Replay buffer
│   └── pretrain/         # Pretraining strategies
├── config/
│   ├── experiments_paws.yaml  # Main Hydra config (composes all sub-configs)
│   ├── agent_cfg/        # Policy hyperparameters
│   ├── reward_cfg/       # Advantage model architecture configs
│   ├── data_cfg/         # Task and feedback collector settings
│   ├── logger_cfg/       # W&B or console logging
│   ├── replay_buffer_cfg/  # Replay buffer settings
│   └── pretrain_cfg/     # Pretraining config
├── task/
│   ├── abs_task.py       # Abstract task/environment interface
│   └── metaworld_task_cpl.py  # Metaworld environment wrapper
├── loggers/
│   ├── Wandb_logger.py   # Weights & Biases integration
│   └── Printer.py        # Console logging
└── utils/
    ├── utils_fn.py       # Seeding, data segmentation, dict utilities
    └── generate_nn.py    # MLP and Transformer builders
```

The training loop in `training.py` runs three alternating phases: (1) collect preference feedback from segments, (2) train the advantage function on preference pairs, (3) update the policy with advantage-weighted gradients. All components are instantiated via Hydra from the `config/` directory.

## License

This project is released under the [MIT License](LICENSE).

## Citation

```bibtex
@inproceedings{
taranovic2026paws,
title={{PAWS}: Preference Learning with Advantage-Weighted Segments},
author={Taranovic, Aleksandar and Celik, Onur and Freymuth, Niklas and Li, Ge and Thilges, Serge and Le, Huy and Hoang, Tai and Rayyes, Rania and Neumann, Gerhard},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=IPeIlnJzYa}
}
```
