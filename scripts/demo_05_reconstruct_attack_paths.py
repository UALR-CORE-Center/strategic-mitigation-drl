from pathlib import Path
import argparse
import json

REPO_ROOT = Path(__file__).resolve().parents[1]

def run(
    org_input_path=None,
    vomm_model_path=None,
    dqn_model_path=None,
    output_path=None,
):
    """
    Demo: reconstruct attack paths using pretrained VOMM and pretrained DQN.
    """
    from src.analysis.attack_path_reconstruction import reconstruct_attack_paths

    if org_input_path is None:
        org_input_path = REPO_ROOT / "results" / "translated_mitigation_maturity_demo.json"
    else:
        org_input_path = Path(org_input_path)

    if vomm_model_path is None:
        vomm_model_path = REPO_ROOT / "pretrained" / "demo_vomm.pkl"
    else:
        vomm_model_path = Path(vomm_model_path)

    if dqn_model_path is None:
        dqn_model_path = REPO_ROOT / "pretrained" / "demo_agent.keras"
    else:
        dqn_model_path = Path(dqn_model_path)

    if output_path is None:
        output_path = REPO_ROOT / "results" / "attack_paths_demo.json"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    reconstruction = reconstruct_attack_paths(
        org_input_path=org_input_path,
        vomm_model_path=vomm_model_path,
        dqn_model_path=dqn_model_path,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(reconstruction, f, indent=2)

    return {
        "status": "ok",
        "step": "attack_path_reconstruction",
        "section": "6",
        "output": str(output_path),
    }

def main():
    parser = argparse.ArgumentParser(description="Reconstruct attack paths for reviewer demo.")
    parser.add_argument("--org-input", default=None)
    parser.add_argument("--vomm", default=None)
    parser.add_argument("--dqn", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    print(
        run(
            org_input_path=args.org_input,
            vomm_model_path=args.vomm,
            dqn_model_path=args.dqn,
            output_path=args.output,
        )
    )

if __name__ == "__main__":
    main()