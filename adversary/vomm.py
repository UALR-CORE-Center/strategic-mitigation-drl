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

    def fit(self, flows: List[Tuple[List[str], float]]) -> "VariableOrderMarkov":
        """Train on a list of (token_sequence, weight)."""
        for tokens, weight in flows:
            if not tokens:
                continue
            self.vocab.update(tokens)
            for i in range(len(tokens)):
                for k in range(1, min(self.max_order, i) + 1):
                    ctx = tuple(tokens[i - k : i])
                    nxt = tokens[i]
                    self.ctx_counts[ctx][nxt] += float(weight)
        return self

    def predict_next(self, history: List[str], topk: int = 5) -> List[Tuple[str, float]]:
        """Return top-k next-token predictions given history."""
        ctx = tuple(history[-self.max_order :])
        dist = self._dist(ctx)
        return sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:topk]

    def _dist(self, ctx: Tuple[str, ...]) -> Dict[str, float]:
        """Smoothed distribution for a context with backoff."""
        if not self.vocab:
            return {}

        if ctx in self.ctx_counts and sum(self.ctx_counts[ctx].values()) >= self.min_count:
            counts = self.ctx_counts[ctx]
            total = sum(counts.values()) + self.alpha * len(self.vocab)
            return {tok: (counts.get(tok, 0.0) + self.alpha) / total for tok in self.vocab}

        return self._dist(ctx[1:]) if ctx else {tok: 1.0 / len(self.vocab) for tok in self.vocab}

    def save(self, path: Path) -> None:
        """Serialize model to JSON+gzip."""
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "meta": {
                "format": "vomm-json",
                "version": SERIALIZATION_VERSION,
                "saved_on": date.today().isoformat(),
            },
            "config": {
                "max_order": self.max_order,
                "min_count": self.min_count,
                "alpha": self.alpha,
            },
            "vocab": sorted(self.vocab),
            "ctx_counts": {_ctx_key(ctx): dict(counts) for ctx, counts in self.ctx_counts.items()},
        }
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(blob, f, separators=(",", ":"))

    @classmethod
    def load(cls, path: Path) -> "VariableOrderMarkov":
        """Deserialize model from JSON+gzip."""
        suffixes = "".join(path.suffixes)
        if not suffixes.endswith(".json.gz"):
            raise ValueError(f"Expected a .json.gz model file, got: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            blob = json.load(f)
        return cls.from_blob(blob)

    @classmethod
    def from_blob(cls, blob: dict) -> "VariableOrderMarkov":
        cfg = blob.get("config", {})
        m = cls(
            max_order=int(cfg.get("max_order", 3)),
            min_count=int(cfg.get("min_count", 2)),
            alpha=float(cfg.get("alpha", 1.0)),
        )
        m.vocab = set(blob.get("vocab", []))
        for k, counts in blob.get("ctx_counts", {}).items():
            m.ctx_counts[_ctx_from_key(k)].update(counts)
        return m
