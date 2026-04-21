# src/adversary/attack_flow_vomm.py
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import json
import gzip
import io

from src.adversary.attack_flow_corpus import AttackFlowCorpusLocal


_CTX_SEP = "\x1f"


def _ctx_to_key(ctx: Tuple[str, ...]) -> str:
    return _CTX_SEP.join(ctx)


def _key_to_ctx(key: str) -> Tuple[str, ...]:
    return tuple(key.split(_CTX_SEP)) if key else ()


class VariableOrderMarkov:
    """
    Minimal Variable-Order Markov Model (VOMM) for token sequences.

    Features:
    - weighted fit from (sequence, weight) pairs
    - add-alpha smoothing
    - variable-order backoff
    - simple JSON / JSON.GZ save and load

    Intended for open-science demo use.
    """

    def __init__(
        self,
        max_order: int = 3,
        min_count: int = 2,
        alpha: float = 1.0,
    ):
        self.max_order = int(max_order)
        self.min_count = int(min_count)
        self.alpha = float(alpha)

        self.ctx_counts: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def fit(self, flows: List[Tuple[List[str], float]]) -> "VariableOrderMarkov":
        """
        Train on weighted token sequences.

        Args:
            flows: list of (tokens, weight)
        """
        for tokens, weight in flows:
            if not tokens:
                continue

            weight = float(weight)
            self.vocab.update(tokens)

            for i in range(len(tokens)):
                for k in range(1, min(self.max_order, i) + 1):
                    ctx = tuple(tokens[i - k : i])
                    nxt = tokens[i]
                    self.ctx_counts[ctx][nxt] += weight

        return self

    def fit_from_corpus(
            self,
            corpus_path: str | Path,
            *,
            min_len: int = 2,
            normalize_per_bundle: bool = True,
            max_bundles: int | None = None,
    ):
        """
        Convenience method: load flows from AttackFlowCorpusLocal and train.

        Args:
            corpus_path: folder or file of attack flow JSONs
        """
        corpus = AttackFlowCorpusLocal(corpus_path)
        flows = corpus.collect_flows(
            min_len=min_len,
            normalize_per_bundle=normalize_per_bundle,
            max_bundles=max_bundles,
        )

        if not flows:
            raise ValueError("No flows were extracted from corpus")

        return self.fit(flows)

    def predict_distribution(self, history: List[str]) -> Dict[str, float]:
        """
        Return full next-token distribution with backoff.
        """
        if not self.vocab:
            raise ValueError("Model vocabulary is empty. Train or load a model first.")

        ctx = tuple(history[-self.max_order :]) if history else ()
        return self._dist(ctx)

    def predict_next(self, history: List[str], topk: int = 5) -> List[Tuple[str, float]]:
        """
        Return top-k next-token predictions.
        """
        dist = self.predict_distribution(history)
        items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
        return items[: max(1, int(topk))]

    def _dist(self, ctx: Tuple[str, ...]) -> Dict[str, float]:
        if ctx in self.ctx_counts and sum(self.ctx_counts[ctx].values()) >= self.min_count:
            counts = self.ctx_counts[ctx]
            V = len(self.vocab)
            total = float(sum(counts.values())) + self.alpha * V
            return {
                tok: (float(counts.get(tok, 0.0)) + self.alpha) / total
                for tok in self.vocab
            }

        if ctx:
            return self._dist(ctx[1:])

        V = len(self.vocab)
        return {tok: 1.0 / V for tok in self.vocab}

    def to_dict(self) -> dict:
        return {
            "max_order": self.max_order,
            "min_count": self.min_count,
            "alpha": self.alpha,
            "vocab": sorted(self.vocab),
            "ctx_counts": {
                _ctx_to_key(ctx): {tok: float(w) for tok, w in counter.items()}
                for ctx, counter in self.ctx_counts.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "VariableOrderMarkov":
        m = cls(
            max_order=int(payload["max_order"]),
            min_count=int(payload["min_count"]),
            alpha=float(payload["alpha"]),
        )
        m.vocab = set(payload["vocab"])

        ctx_counts: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        for ctx_key, nxt_map in payload["ctx_counts"].items():
            ctx = _key_to_ctx(ctx_key)
            ctx_counts[ctx] = Counter({tok: float(w) for tok, w in nxt_map.items()})
        m.ctx_counts = ctx_counts
        return m

    def save(self, path: str | Path) -> None:
        """
        Save model to .json or .json.gz
        """
        path = Path(path)
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")

        path.parent.mkdir(parents=True, exist_ok=True)

        if "".join(path.suffixes).lower().endswith(".json.gz"):
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as f:
                f.write(payload)
            path.write_bytes(buf.getvalue())
        elif path.suffix.lower() == ".json":
            path.write_bytes(payload)
        else:
            raise ValueError("Supported save formats are .json and .json.gz")

    @classmethod
    def load(cls, path: str | Path) -> "VariableOrderMarkov":
        """
        Load model from .json or .json.gz
        """
        path = Path(path)
        suffixes = "".join(path.suffixes).lower()

        if suffixes.endswith(".json.gz"):
            with gzip.GzipFile(fileobj=io.BytesIO(path.read_bytes()), mode="rb") as f:
                payload = json.loads(f.read().decode("utf-8"))
            return cls.from_dict(payload)

        if suffixes.endswith(".json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            return cls.from_dict(payload)

        raise ValueError("Supported load formats are .json and .json.gz")