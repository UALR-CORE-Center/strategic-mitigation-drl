# src/synthetic_data_generator/csf_generator.py
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


REQUIRED_COLS = [
    "Practice ID",
    "Lower Boundary (b1)",
    "Middle Boundary (b2)",
    "Upper Boundary (b3)",
]


def load_practice_boundaries_csv(path: Path | str) -> pd.DataFrame:
    """Load practice boundaries from a CSV shipped with the repo."""
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    return df[REQUIRED_COLS].copy()


def save_orgs_to_json(org_records: list[dict], outfile: str | Path, **json_kw) -> None:
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(org_records, f, **({"indent": 2} | json_kw))


def draw_latent_scores(
    n_orgs: int,
    bucket_probs: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
    jitter_sd: float = 0.25,
    rng: np.random.Generator | None = None,
    clip_range: tuple[float, float] = (1.0, 4.0),
) -> np.ndarray:
    """Generate continuous latent maturity scores (optionally clipped)."""
    if not np.isclose(sum(bucket_probs), 1.0):
        raise ValueError("bucket_probs must sum to 1.0")

    rng = rng or np.random.default_rng()
    buckets = np.array([1.0, 2.0, 3.0, 4.0])

    counts = np.round(np.array(bucket_probs) * n_orgs).astype(int)
    diff = n_orgs - counts.sum()
    if diff != 0:
        counts[np.argmax(counts)] += diff

    base_scores = np.repeat(buckets, counts)
    rng.shuffle(base_scores)

    scores = base_scores + rng.normal(0.0, jitter_sd, size=n_orgs)

    if clip_range is not None:
        lo, hi = clip_range
        scores = np.clip(scores, lo, hi)

    return scores


def generate_org_tiers(
    df_boundaries: pd.DataFrame,
    n_orgs: int,
    bucket_probs: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
    jitter_sd: float = 0.25,
    seed: int | None = None,
) -> list[dict]:
    """Simulate practice tiers per org using an ordered-logit model."""
    rng = np.random.default_rng(seed)

    scores = draw_latent_scores(
        n_orgs=n_orgs,
        bucket_probs=bucket_probs,
        jitter_sd=jitter_sd,
        rng=rng,
        clip_range=(1.0, 4.0),
    )

    practice_ids = df_boundaries["Practice ID"].to_list()
    boundaries = df_boundaries[
        ["Lower Boundary (b1)", "Middle Boundary (b2)", "Upper Boundary (b3)"]
    ].to_numpy()

    org_records: list[dict] = []
    for org_idx, s in enumerate(scores):
        cdfs = expit(boundaries - s)  # (P, 3)

        probs = np.column_stack([
            cdfs[:, 0],
            cdfs[:, 1] - cdfs[:, 0],
            cdfs[:, 2] - cdfs[:, 1],
            1.0 - cdfs[:, 2],
        ])  # (P, 4)

        u = rng.random(len(practice_ids))
        tiers = (u[:, None] > probs.cumsum(axis=1)).sum(axis=1) + 1

        org_dict = {"org_id": int(org_idx)} | dict(zip(practice_ids, tiers.tolist()))
        org_records.append(org_dict)

    return org_records
