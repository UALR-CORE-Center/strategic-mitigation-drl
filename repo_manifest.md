# Repository Manifest: strategic-mitigation-drl

## Summary
- Repo root: `C:\Users\mgt_pdhuff\Documents\GitHub\pdhuff\strategic-mitigation-drl`
- Total files included: 33
- Dependency/config files found: 1
- Candidate entrypoints: 2
- Candidate scripts: 3
- Candidate tests: 0

## Folder Tree
```text
strategic-mitigation-drl/
├── data/
│   ├── mitre_attack_flow_samples/
│   │   ├── Hive Ransomware.json
│   │   ├── README.md
│   │   └── Vice Society.json
│   ├── org_profiles/
│   ├── snapshot/
│   ├── combined_ablation_results.csv
│   └── csf_practice_boundaries.csv
├── docs/
├── pretrained/
│   └── demo_agent.keras
├── results/
│   ├── figures/
│   └── synthetic_org_tiers/
│       ├── 100_synthetic_org_tiers.json
│       ├── 10_synthetic_org_tiers.json
│       └── 50_synthetic_org_tiers.json
├── scripts/
│   ├── __init__.py
│   ├── ablation_figure_creator.py
│   └── generate_repo_manifest.py
├── src/
│   ├── adversary/
│   │   ├── __init__.py
│   │   ├── cli.py
│   │   ├── flow_extract.py
│   │   └── vomm.py
│   ├── analysis/
│   │   └── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── agent.py
│   │   ├── environment.py
│   │   ├── threat_actor_simulator.py
│   │   └── utils.py
│   ├── environment/
│   │   └── __init__.py
│   ├── synthetic_data_generator/
│   │   ├── __init__.py
│   │   ├── cli.py
│   │   ├── csf_generator.py
│   │   └── parameters.yaml
│   └── __init__.py
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── run_reviewer_demo.py
```

## Dependency and Build Files
- `requirements.txt` — Python dependency list.

## Candidate Entrypoints
- `src/adversary/cli.py`
- `src/synthetic_data_generator/cli.py`

## Candidate Scripts
- `scripts/__init__.py`
- `scripts/ablation_figure_creator.py`
- `scripts/generate_repo_manifest.py`

## Candidate High-Value Files
- `README.md`
- `data/mitre_attack_flow_samples/README.md`
- `requirements.txt`

## Candidate Test Files
- None detected.

## File Inventory
```text
.gitignore
LICENSE
README.md
requirements.txt
run_reviewer_demo.py
data/combined_ablation_results.csv
data/csf_practice_boundaries.csv
data/mitre_attack_flow_samples/Hive Ransomware.json
data/mitre_attack_flow_samples/README.md
data/mitre_attack_flow_samples/Vice Society.json
pretrained/demo_agent.keras
results/synthetic_org_tiers/100_synthetic_org_tiers.json
results/synthetic_org_tiers/10_synthetic_org_tiers.json
results/synthetic_org_tiers/50_synthetic_org_tiers.json
scripts/__init__.py
scripts/ablation_figure_creator.py
scripts/generate_repo_manifest.py
src/__init__.py
src/adversary/__init__.py
src/adversary/cli.py
src/adversary/flow_extract.py
src/adversary/vomm.py
src/analysis/__init__.py
src/core/__init__.py
src/core/agent.py
src/core/environment.py
src/core/threat_actor_simulator.py
src/core/utils.py
src/environment/__init__.py
src/synthetic_data_generator/__init__.py
src/synthetic_data_generator/cli.py
src/synthetic_data_generator/csf_generator.py
src/synthetic_data_generator/parameters.yaml
```

## Selected File Previews
### `README.md`
- Purpose: Project overview and setup instructions.
- Size: 3.0 KB
- Preview hash: `f172434d48e0`

```text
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
... (truncated)
```

### `data/mitre_attack_flow_samples/README.md`
- Purpose: Project overview and setup instructions.
- Size: 0.3 KB
- Preview hash: `42e8deaea655`

```text
# MITRE ATT&CK Flow Sample Bundles (Optional)

These JSON bundles are example inputs produced using the MITRE ATT&CK Flow tooling.
They are provided as supplementary material to illustrate the format used for flow extraction.

These files are not required to run the reviewer demo or to reproduce the paper’s reported results.
```

### `src/adversary/cli.py`
- Purpose: Likely Python entrypoint or command interface.
- Size: 2.3 KB
- Preview hash: `32c31aca6d24`

```text
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import List, Tuple

from src.adversary.vomm import VariableOrderMarkov


def load_sample_flows(path: Path) -> List[Tuple[List[str], float]]:
    """
    Load sample flows from a JSONL.gz file where each line is:
      {"tokens": [...], "weight": 0.123}
    """
    flows: list[tuple[list[str], float]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            flows.append((obj["tokens"], float(obj.get("weight", 1.0))))
    return flows


def cmd_predict(args: argparse.Namespace) -> None:
    model = VariableOrderMarkov.load(Path(args.model))
    history = args.history.split(",") if args.history else []
    preds = model.predict_next(history, topk=args.topk)
    for tok, p in preds:
        print(f"{tok}\t{p:.6f}")


def cmd_train_sample(args: argparse.Namespace) -> None:
    flows = load_sample_flows(Path(args.sample_flows))
    model = VariableOrderMarkov(max_order=args.max_order, min_count=args.min_count, alpha=args.alpha).fit(flows)
    model.save(Path(args.out))
    print(f"Wrote model: {args.out}")
... (truncated)
```

### `src/synthetic_data_generator/cli.py`
- Purpose: Likely Python entrypoint or command interface.
- Size: 2.0 KB
- Preview hash: `456c8650f6a4`

```text
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.synthetic_data_generator.csf_generator import (
    load_practice_boundaries_csv,
    generate_org_tiers,
    save_orgs_to_json,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic CSF maturity tiers.")
    ap.add_argument("--boundaries", type=str, default="data/csf_practice_boundaries.csv",
                    help="CSV file containing practice boundaries (b1,b2,b3).")
    ap.add_argument("--outdir", type=str, default="results/synthetic_org_tiers",
                    help="Output directory for generated JSON.")
    ap.add_argument("--n", type=int, nargs="+", default=[10, 50, 100],
                    help="Organization counts to generate (space-separated).")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed.")
    ap.add_argument("--params", type=str, default="synthetic_data_generator/parameters.yaml",
                    help="YAML file with bucket_probs and jitter_sd.")
    args = ap.parse_args()

    params_path = Path(args.params)
    if params_path.exists():
        params = yaml.safe_load(params_path.read_text()) or {}
    else:
        params = {}

    bucket_probs = tuple(params.get("bucket_probs", [0.40, 0.30, 0.20, 0.10]))
    jitter_sd = float(params.get("jitter_sd", 0.25))

    df = load_practice_boundaries_csv(args.boundaries)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
... (truncated)
```

### `requirements.txt`
- Purpose: Python dependency list.
- Size: 0.1 KB
- Preview hash: `dd3c8c36a82c`

```text
PyYAML~=6.0.3
numpy~=2.4.1
pandas~=3.0.0
scipy~=1.17.0
gymnasium~=1.2.3
keras~=3.13.2
matplotlib
```

### `scripts/__init__.py`
- Purpose: Utility or automation script.
- Size: 0.0 KB
- Preview hash: `e3b0c44298fc`

```text

```

### `scripts/ablation_figure_creator.py`
- Purpose: Utility or automation script.
- Size: 6.8 KB
- Preview hash: `565876bb1279`

```text
from pathlib import Path
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.ticker import FuncFormatter


def plot_ablation_results(
    input_csv,
    output_png="improved_average_reward_in_memory.png",
    late_training_start=120000,
    late_training_end=200000,
    show=True,
):
    """
    Generate improved ablation comparison plot.

    Args:
        input_csv (str | Path): Path to combined CSV file
        output_png (str | Path): Output image path
        late_training_start (int): Episode where highlighted late-training region begins
        late_training_end (int): Episode where highlighted late-training region ends
        show (bool): Whether to display the plot
    """
    run_columns_preferred = [
        "Base Case",
        "Adversary Budget 50",
        "Adversary Budget 150",
        "Defender Budget 50",
        "Defender Budget 150",
        "Decay 250",
        "Decay 1000",
        "Batch 32",
        "Batch 128",
    ]

    primary_run = "Decay 1000"
    secondary_run = "Defender Budget 150"
... (truncated)
```

### `scripts/generate_repo_manifest.py`
- Purpose: Utility or automation script.
- Size: 17.6 KB
- Preview hash: `b829ac4706f6`

```text
#!/usr/bin/env python3
"""
generate_repo_manifest.py

Generate a repository manifest that gives an LLM a useful view of a repo:
- full folder tree
- important file candidates
- optional previews of key text files
- dependency file detection
- script / entrypoint hints

Usage:
    python generate_repo_manifest.py /path/to/repo
    python generate_repo_manifest.py . --output repo_manifest.md
    python generate_repo_manifest.py . --max-preview-lines 60 --max-file-size-kb 256

Notes:
- Skips common large / irrelevant folders by default.
- Avoids reading binary files.
- Truncates previews to keep the manifest compact.
- Intended for prompt/context generation, not archival fidelity.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
from pathlib import Path
from typing import Iterable, List, Sequence


DEFAULT_EXCLUDE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    "__pycache__",
... (truncated)
```

### `src/__init__.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 0.0 KB
- Preview hash: `e3b0c44298fc`

```text

```

### `src/core/agent.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 12.5 KB
- Preview hash: `1a7738fcc8c7`

```text
from __future__ import annotations

from collections import deque
import datetime
import os
import random
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import tensorflow
import keras

from gymnasium.spaces import utils as gym_utils
from keras import Model
from keras.src.layers import Dense, Input, concatenate, Flatten, BatchNormalization
from keras.src.optimizers import Adam
from keras.losses import Huber
from scipy.optimize import milp, LinearConstraint, Bounds

from src.core.utils import COST_COMPLEXITY_TO_PERCENT


class Agent:
    def __init__(
        self,
        env,
        backup_name: str,
        resource_amount: int = 100,
        num_processes: int = 1,
        load_path: str | None = None,
        mitigations_cache: Optional[Sequence[Any]] = None,
        techniques_cache: Optional[Sequence[Any]] = None,
        epsilon: float = 1.0,
        memory_length: int = 10_000,
        learning_rate: float = 0.0001,
        warm_up_size: int = 500,
        decay_steps: int = 2_000,
        action_selection: str = "greedy",
        log_dir: str = "persistent/logs/fit",
    ):
... (truncated)
```

### `src/core/utils.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 3.3 KB
- Preview hash: `55cb8b6ba424`

```text
from enum import Enum

class TacticEnum(Enum):
    ATTACK_INIT = 0, 'Attack Init'
    INITIAL_ACCESS = 1, 'Initial Access'
    EXECUTION = 2, 'Execution'
    PERSISTENCE = 3, 'Persistence'
    EVASION = 4, 'Evasion'
    COMMAND_AND_CONTROL = 5, 'Command and Control'
    COLLECTION = 6, 'Collection'
    IMPACT = 7, 'Impact'


PHASE_TO_PHASE = {
    TacticEnum.ATTACK_INIT: [TacticEnum.INITIAL_ACCESS],
    TacticEnum.INITIAL_ACCESS: [TacticEnum.EXECUTION],
    TacticEnum.EXECUTION: [TacticEnum.PERSISTENCE],
    TacticEnum.PERSISTENCE: [TacticEnum.EVASION],
    TacticEnum.EVASION: [TacticEnum.COMMAND_AND_CONTROL],
    TacticEnum.COMMAND_AND_CONTROL: [TacticEnum.COLLECTION],
    TacticEnum.COLLECTION: [TacticEnum.IMPACT],
}

SCALE_OPTIONS_TO_LIKELIHOOD = {
    0: 0.1,  # VERY_LOW
    1: 0.3,  # LOW
    2: 0.5,  # MEDIUM
    3: 0.7,  # HIGH
    4: 0.9,  # VERY_HIGH
}

TECHNIQUE_SUCCESS = {
    0: 0.90,  # Very Low
    1: 0.60,  # Low
    2: 0.40,  # Medium
    3: 0.27,  # High
    4: 0.18,  # Very High
}
... (truncated)
```

### `run_reviewer_demo.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 6.1 KB
- Preview hash: `6696a5be1c83`

```text
"""
run_reviewer_demo.py

Reviewer demo:
- Load snapshot data
- Create environment + agent
- Load pretrained model
- Run a few episodes
- Print mitigations selected and reconstructed attack path (TACTIC:TECHNIQUE history)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import keras

from src.core.environment import Environment
from src.core.agent import Agent


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_gz_json(path: Path):
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _pretty_mit(m: Any) -> str:
    if isinstance(m, dict):
        return m.get("mitigation_id", "<unknown>")
    return getattr(m, "mitigation_id", "<unknown>")
... (truncated)
```

### `src/adversary/__init__.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 0.0 KB
- Preview hash: `e3b0c44298fc`

```text

```

### `src/adversary/flow_extract.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 1.5 KB
- Preview hash: `259a4a55901f`

```text
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

# NOTE: Optional dependency imports are inside functions on purpose.


def collect_flows_from_attack_flow_bundles(flow_dir: Path, pattern: str = "*.json") -> List[Tuple[List[str], float]]:
    """
    Extract tokenized ATT&CK flows from attack-flow JSON bundles (optional feature).

    Requires optional dependencies:
      - networkx
      - attack_flow (attack-flow library)

    If you do not have these dependencies, use the provided sample flows:
      data/attack_flows_sample.jsonl.gz
    """
    try:
        import networkx as nx  # noqa: F401
        from attack_flow.graph import bundle_to_networkx
        from attack_flow.model import load_attack_flow_bundle
    except Exception as exc:
        raise RuntimeError(
            "Optional dependencies missing for raw flow extraction. "
            "Install extras or use the provided sample flow file in data/."
        ) from exc

    # Local imports of your extraction logic if needed:
    from src.adversary import extract_flows, normalise  # if you split further
    # If you keep extract_flows in this file, move it here instead.

    all_flows: list[tuple[list[str], float]] = []
    for bundle in flow_dir.glob(pattern):
        af = load_attack_flow_bundle(bundle)
        G = bundle_to_networkx(af)
        bundle_flows = extract_flows(G)
        bundle_flows = normalise(bundle_flows)
        all_flows.extend(bundle_flows)
... (truncated)
```

### `src/adversary/vomm.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 4.2 KB
- Preview hash: `1a747d9da28e`

```text
from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

CTX_SEP = "|"
SERIALIZATION_VERSION = 1


def _ctx_key(ctx: tuple[str, ...]) -> str:
    return CTX_SEP.join(ctx)


def _ctx_from_key(s: str) -> tuple[str, ...]:
    return tuple(s.split(CTX_SEP)) if s else tuple()


class VariableOrderMarkov:
    """
    Variable-Order Markov Model (VOMM) over token sequences.

    This core module is dependency-light and supports:
    - fitting from tokenized flows
    - next-token prediction
    - JSON and gzip serialization

    Flow extraction from external corpora is intentionally separated into `adversary/flow_extract.py`
    to avoid optional-dependency issues.
    """

    def __init__(self, max_order: int = 3, min_count: int = 2, alpha: float = 1.0):
        self.max_order = max_order
        self.min_count = min_count
        self.alpha = alpha
        self.ctx_counts = defaultdict(Counter)  # ctx -> Counter(next_token)
        self.vocab: set[str] = set()
... (truncated)
```

### `src/analysis/__init__.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 0.0 KB
- Preview hash: `e3b0c44298fc`

```text

```

### `src/core/__init__.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 0.0 KB
- Preview hash: `e3b0c44298fc`

```text

```

### `src/core/environment.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 15.7 KB
- Preview hash: `22f938263410`

```text
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import copy
import json
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.core.threat_actor_simulator import ThreatActorSimulator


def _get_id(obj: Any, field: str) -> Any:
    """Support dict snapshots or lightweight objects."""
    if isinstance(obj, dict):
        return obj[field]
    return getattr(obj, field)


def _count(x: Any) -> int:
    """Support list/tuple and queryset-like objects that might have .count()."""
    if hasattr(x, "count") and callable(getattr(x, "count")):
        try:
            return int(x.count())
        except TypeError:
            pass
    return len(x)


def _as_list(x: Any) -> list:
    """Support list/tuple/queryset-like."""
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    # queryset-like: allow iteration
... (truncated)
```

### `src/core/threat_actor_simulator.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 19.3 KB
- Preview hash: `1b9f15172cf1`

```text
"""
threat_actor_simulator.py

A Django-free threat actor simulator driven by a Variable Order Markov Model (VOMM/VMM).
Uses snapshot data (dicts/lists) instead of ORM querysets.

Expected snapshot shapes (minimal):
- adversary_cache items: {
    "adversary_id": "adv-1" (or "id"),
    "type": "...",
    "sophistication": int,
    "resources": [int, ...],
    "verified_techniques": ["T1059", ...]  # optional
  }

- techniques_cache items: {
    "technique_id": "T1059",
    "tactic": ["ta0002", ...] or "tactic": "ta0002",
    "attack_cost": "<enum/int/str>",
    "attack_complexity": "<enum/int/str>"
  }

- mitigation_cache items: {
    "mitigation_id": "M1037",
    "effectiveness": {
        "default": 0.33,
        "by_adversary_id": {"adv-1": 0.6, ...},
        "by_type_soph": {"ransomware:4": 0.55, ...},
        "by_type": {"ransomware": 0.5, ...},
        "by_technique": {"T1059": 0.4, ...},  # optional
        "by_adv_technique": {"adv-1:T1059": 0.7, ...}  # optional
    }
  }

- technique_mitigation_map (passed to ctor): list of edges:
  {"technique_id": "T1059", "mitigation_id": "M1037"}

You can keep your existing constants (SCALE_OPTIONS_TO_LIKELIHOOD, etc.) in your repo-local utils.py.
"""
... (truncated)
```

### `src/environment/__init__.py`
- Purpose: Potentially relevant source or configuration file.
- Size: 0.0 KB
- Preview hash: `e3b0c44298fc`
