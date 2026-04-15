# Strategic Mitigation Planning with Deep Reinforcement Learning

This repository contains the research artifacts for the paper:

**“Strategic Mitigation Planning for Cyber Defense through Deep Reinforcement Learning and Attack-Path Modeling”**

The artifacts provided here are intended to support evaluation of the paper’s scientific contributions, including the environment formulation, adversary modeling, learning approach, and empirical results.


## Overview

This repository provides a research reference implementation of the methods described in the paper. It is designed to support inspection, replay of representative results, and optional experimentation. The repository does not contain production deployment code or proprietary system components.

## Contents

The repository includes:

- A simulation environment for strategic cyber-defense mitigation planning
- A synthetic data generator for organizational NIST CSF maturity profiles
- A Variable-Order Markov Model (VOMM) for adversary technique sequencing
- A Deep Q-Network (DQN) agent for mitigation selection
- Attack-path reconstruction and beam-search analysis code
- Pretrained model checkpoints and cached evaluation outputs
- Configuration files and scripts to reproduce reported figures

All components are implemented as standalone Python modules and do not depend on external services or proprietary frameworks.

## Repository Structure

- `environment/` — Defender state, cost and budget model, transitions, and reward formulation
- `adversary/` — Attack-flow parsing and VOMM-based adversary sequencing
- `synthetic_data/` — Ordered-logit generator for CSF maturity profiles
- `agent/` — DQN agent and policy logic
- `analysis/` — Attack-path reconstruction and interpretability tools
- `experiments/` — Training, evaluation, and figure reproduction scripts
- `configs/` — Experiment and hyperparameter configurations
- `pretrained/` — Pretrained DQN checkpoints and training metadata
- `data/` — Sample serialized defender and adversary profiles
- `results/` — Cached evaluation metrics, attack paths, and mitigation plans
- `scripts/` — Helper scripts for setup and execution

## Notes on Computational Cost

Training the deep reinforcement learning agent is computationally expensive and is **not required** for artifact evaluation.

To support practical review, this repository includes:
- Pretrained DQN model checkpoints
- Serialized adversary and defender profiles
- Cached evaluation outputs and attack-path reconstructions

These artifacts allow reviewers to replay representative experiments and validate results without retraining. Training scripts and configurations are included for completeness and optional experimentation.

### Reviewer Demo (Recommended)

The reviewer demo replays representative results using pretrained models and cached inputs.
It does not regenerate synthetic data or retrain models.

```bash
python run_reviewer_demo.py
