from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import List, Tuple

from adversary.vomm import VariableOrderMarkov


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


def main() -> None:
    ap = argparse.ArgumentParser(description="VOMM utilities (review-friendly).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="Predict next token from a pretrained VOMM.")
    p.add_argument("--model", default="pretrained/attackflows_latest.json.gz")
    p.add_argument("--history", default="", help="Comma-separated token history.")
    p.add_argument("--topk", type=int, default=5)
    p.set_defaults(func=cmd_predict)

    t = sub.add_parser("train-sample", help="Train a VOMM from the provided sample flows (fast).")
    t.add_argument("--sample-flows", default="data/attack_flows_sample.jsonl.gz")
    t.add_argument("--max-order", type=int, default=3)
    t.add_argument("--min-count", type=int, default=2)
    t.add_argument("--alpha", type=float, default=1.0)
    t.add_argument("--out", default="results/vomm_sample_trained.json.gz")
    t.set_defaults(func=cmd_train_sample)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
