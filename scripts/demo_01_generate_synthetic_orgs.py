# scripts/demo_01_generate_synthetic_orgs.py
from __future__ import annotations

from pathlib import Path
import argparse
import json

import yaml

from src.synthetic_data_generator.csf_generator import (
    load_practice_boundaries_csv,
    generate_org_tiers,
    save_orgs_to_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(
    output_path: str | Path | None = None,
    num_orgs: int = 10,
    parameters_path: str | Path | None = None,
    boundaries_path: str | Path | None = None,
    seed: int = 42,
) -> dict:
    """
    Reviewer demo: generate synthetic organization maturity samples aligned with Section 4.2.
    """

    if boundaries_path is None:
        boundaries_path = REPO_ROOT / "data" / "csf_practice_boundaries.csv"
    else:
        boundaries_path = Path(boundaries_path)

    if parameters_path is None:
        parameters_path = REPO_ROOT / "src" / "synthetic_data_generator" / "parameters.yaml"
    else:
        parameters_path = Path(parameters_path)

    if output_path is None:
        output_path = (
            REPO_ROOT
            / "results"
            / "synthetic_org_tiers"
            / f"{num_orgs}_synthetic_org_tiers_demo.json"
        )
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    params = {}
    if parameters_path.exists():
        with open(parameters_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}

    bucket_probs = tuple(params.get("bucket_probs", [0.40, 0.30, 0.20, 0.10]))
    jitter_sd = float(params.get("jitter_sd", 0.25))

    df = load_practice_boundaries_csv(boundaries_path)

    orgs = generate_org_tiers(
        df_boundaries=df,
        n_orgs=int(num_orgs),
        bucket_probs=bucket_probs,
        jitter_sd=jitter_sd,
        seed=int(seed),
    )

    save_orgs_to_json(orgs, output_path)

    preview = orgs[:2]

    return {
        "status": "ok",
        "step": "synthetic_org_generation",
        "section": "4.2",
        "boundaries": str(boundaries_path),
        "parameters": str(parameters_path),
        "output": str(output_path),
        "num_orgs": int(num_orgs),
        "seed": int(seed),
        "preview": preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic organization samples for reviewer demo."
    )
    parser.add_argument("--num-orgs", type=int, default=10)
    parser.add_argument("--output", default=None)
    parser.add_argument("--parameters", default=None)
    parser.add_argument("--boundaries", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run(
        output_path=args.output,
        num_orgs=args.num_orgs,
        parameters_path=args.parameters,
        boundaries_path=args.boundaries,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()