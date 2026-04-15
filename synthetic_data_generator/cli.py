from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from synthetic_data_generator.csf_generator import (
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

    for n_orgs in args.n:
        records = generate_org_tiers(
            df_boundaries=df,
            n_orgs=int(n_orgs),
            bucket_probs=bucket_probs,  # type: ignore[arg-type]
            jitter_sd=jitter_sd,
            seed=int(args.seed),
        )
        outfile = outdir / f"{n_orgs}_synthetic_org_tiers.json"
        save_orgs_to_json(records, outfile)
        print(f"Wrote: {outfile}")


if __name__ == "__main__":
    main()
