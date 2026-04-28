# Strategic Mitigation Planning with Deep Reinforcement Learning

This repository contains the open-science artifacts for the paper:

**“Strategic Mitigation Planning for Cyber Defense through Deep Reinforcement Learning and Attack-Path Modeling”**

It provides a self-contained, reproducible research pipeline for evaluating strategic cyber-defense mitigation planning under budget constraints.

## Overview
This repository implements an end-to-end mitigation planning pipeline:

```text
Synthetic Organizations -> Mitigation Maturity -> Adversary Model (VOMM)
-> DQN Policy -> Attack Path Reconstruction -> Mitigation Plan Optimization
```

The code is designed for reproducibility, transparency and reviewability. This is a research reference implementation, and not a production system.

## What Reviewers Should Do First

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full demo pipeline
```bash
python run_reviewer_demo.py
```

### 3. Inspect outputs
All outputs are written to:

```text
results/
```

Key artifacts:

* `attack_paths_demo.json` — reconstructed adversary attack paths
* `mitigation_plan_demo.json` — optimized mitigation plan
* `reviewer_demo_manifest.json` — summary of generated artifacts
* `figures/` — paper figures

## Repository Structure

```text
strategic-mitigation-drl/
├── data/                      # Small, static demo datasets
├── pretrained/                # Pretrained VOMM + DQN models
├── results/                   # Generated outputs (ignored by git)
│   ├── figures/
│   ├── models/
│   ├── synthetic_org_tiers/
│   └── ...
├── scripts/                   # Step-by-step demo pipeline
│   ├── demo_01_generate_synthetic_orgs.py
│   ├── demo_02_translate_csf_to_mitigation.py
│   ├── demo_03_train_vomm.py
│   ├── demo_04_train_dqn_smoke.py
│   ├── demo_05_reconstruct_attack_paths.py
│   ├── demo_06_optimize_mitigation_plan.py
│   └── demo_07_generate_paper_figures.py
├── src/
│   ├── core/                  # Environment, Agent, training logic
│   ├── adversary/             # VOMM + adversary simulation
│   ├── analysis/              # Reconstruction + optimization
│   └── services/              # CDA orchestration
├── run_reviewer_demo.py       # One-command pipeline
├── README.md
└── requirements.txt
```

## Pipeline Description
1. Synthetic Organizations - Generates structured NIST CSF maturity profiles.
2. Translation - Maps CSF practices to mitigation maturity levels.
3. Adversary Modeling (VOMM) - Learns attack sequence likelihoods from ATT&CK flow data.
4. DQN Training (Smoke Demo) - Trains a small Deep Q-Network for mitigation selection; full-scale training is not required for review.
5. Attack Path Reconstruction - Uses beam search, VOMM, and DQN to generate likely attack paths under defense.
6. Mitigation Plan Optimization - Solves a budget-constrained 0/1 knapsack problem to select optimal mitigations.
7. Figure Generation - Produces plots used in the paper.

## Key Contributions Demonstrated
* Constrained MDP formulation for cyber defense planning
* Integration of threat intelligence (VOMM) with RL policy
* Beam-search reconstruction of attack-defense interactions
* Budget-aware mitigation optimization
* End-to-end explainability of decisions

## Computational Cost
Full DRL training requires several days of training on high-end computing equipment and is therefore not required.

This repo includes:
* Pretrained DQN model (`pretrained/`)
* Pretrained VOMM model
* Seed input data for organizations and adversaries
* Cached intermediate outputs

The reviewer demo runs in seconds on a standard laptop.

## Reproducibility Notes
* All randomness is seeded where applicable
* No external APIs or services are required
* All required data is included in `data/` and `pretrained/`
* Outputs are deterministic for the demo pipeline

## Notes on `results/`
The `results/` directory contains generated artifacts and is not tracked by git. Contents include TensorBoard logs, intermediate JSON outputs, and figures

## License

See `LICENSE` file.
