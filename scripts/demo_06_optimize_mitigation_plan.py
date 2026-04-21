from pathlib import Path
import argparse
import json

REPO_ROOT = Path(__file__).resolve().parents[1]

def run(
    reconstruction_input_path=None,
    output_path=None,
    budget=100.0,
):
    """
    Demo: compute budget-feasible mitigation plan from reconstructed attack paths.
    """
    from src.analysis.mitigation_optimizer import optimize_mitigation_plan

    if reconstruction_input_path is None:
        reconstruction_input_path = REPO_ROOT / "results" / "attack_paths_demo.json"
    else:
        reconstruction_input_path = Path(reconstruction_input_path)

    if output_path is None:
        output_path = REPO_ROOT / "results" / "mitigation_plan_demo.json"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(reconstruction_input_path, "r", encoding="utf-8") as f:
        reconstruction = json.load(f)

    plan = optimize_mitigation_plan(
        reconstruction=reconstruction,
        budget=budget,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    return {
        "status": "ok",
        "step": "mitigation_plan_optimization",
        "section": "future",
        "budget": budget,
        "output": str(output_path),
    }

def main():
    parser = argparse.ArgumentParser(description="Optimize mitigation plan for reviewer demo.")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--budget", type=float, default=100.0)
    args = parser.parse_args()

    print(
        run(
            reconstruction_input_path=args.input,
            output_path=args.output,
            budget=args.budget,
        )
    )

if __name__ == "__main__":
    main()