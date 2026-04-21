# scripts/demo_03_train_vomm.py
from __future__ import annotations

from pathlib import Path
import argparse
import json

from src.adversary.attack_flow_vomm import VariableOrderMarkov

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(
    flow_dir: str | Path | None = None,
    output_model_path: str | Path | None = None,
    max_order: int = 3,
    min_count: int = 2,
    alpha: float = 1.0,
    preview_history: list[str] | None = None,
) -> dict:
    """
    Reviewer demo: train a VOMM from sample ATT&CK Flow files, aligned with Section 4.3.
    """

    if flow_dir is None:
        flow_dir = REPO_ROOT / "data" / "mitre_attack_flow_samples"
    else:
        flow_dir = Path(flow_dir)

    if output_model_path is None:
        output_model_path = REPO_ROOT / "pretrained" / "demo_vomm.json.gz"
    else:
        output_model_path = Path(output_model_path)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    model = VariableOrderMarkov(
        max_order=max_order,
        min_count=min_count,
        alpha=alpha,
    )
    model.fit_from_corpus(flow_dir)
    model.save(output_model_path)

    preview_predictions = (
        model.predict_next(preview_history, topk=5)
        if preview_history
        else []
    )

    return {
        "status": "ok",
        "step": "vomm_training",
        "section": "4.3",
        "flow_dir": str(flow_dir),
        "output_model": str(output_model_path),
        "max_order": max_order,
        "min_count": min_count,
        "alpha": alpha,
        "vocab_size": len(model.vocab),
        "num_contexts": len(model.ctx_counts),
        "preview_history": preview_history or [],
        "preview_predictions": preview_predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train demo VOMM from sample ATT&CK Flow files."
    )
    parser.add_argument("--flow-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-order", type=int, default=3)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--preview-history",
        nargs="*",
        default=None,
        help="Optional token history for preview prediction, e.g. TA0001:T1190 TA0006:T1136.001",
    )
    args = parser.parse_args()

    result = run(
        flow_dir=args.flow_dir,
        output_model_path=args.output,
        max_order=args.max_order,
        min_count=args.min_count,
        alpha=args.alpha,
        preview_history=args.preview_history,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()