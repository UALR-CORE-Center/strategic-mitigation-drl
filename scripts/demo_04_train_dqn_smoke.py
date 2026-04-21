from pathlib import Path
import argparse
import json

REPO_ROOT = Path(__file__).resolve().parents[1]

def run(
    translated_input_path=None,
    vomm_model_path=None,
    output_model_path=None,
    episodes=100,
):
    """
    Demo: short DQN training smoke test aligned with Section 5.
    This is not intended to reproduce the full paper model.
    """
    from src.core.environment import build_environment
    from src.core.agent import train_dqn_smoke

    if translated_input_path is None:
        translated_input_path = REPO_ROOT / "results" / "translated_mitigation_maturity_demo.json"
    else:
        translated_input_path = Path(translated_input_path)

    if vomm_model_path is None:
        vomm_model_path = REPO_ROOT / "pretrained" / "demo_vomm.pkl"
    else:
        vomm_model_path = Path(vomm_model_path)

    if output_model_path is None:
        output_model_path = REPO_ROOT / "results" / "demo_agent_smoke.keras"
    else:
        output_model_path = Path(output_model_path)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    env = build_environment(
        translated_input_path=translated_input_path,
        vomm_model_path=vomm_model_path,
    )

    metrics = train_dqn_smoke(
        env=env,
        episodes=episodes,
        output_model_path=output_model_path,
    )

    metrics_path = output_model_path.with_suffix(".json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "status": "ok",
        "step": "dqn_training_smoke",
        "section": "5",
        "episodes": episodes,
        "output_model": str(output_model_path),
        "metrics": str(metrics_path),
    }

def main():
    parser = argparse.ArgumentParser(description="Run short DQN training smoke test.")
    parser.add_argument("--translated-input", default=None)
    parser.add_argument("--vomm", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()

    print(
        run(
            translated_input_path=args.translated_input,
            vomm_model_path=args.vomm,
            output_model_path=args.output,
            episodes=args.episodes,
        )
    )

if __name__ == "__main__":
    main()