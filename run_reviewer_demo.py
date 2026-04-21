from pathlib import Path
import json

from scripts.demo_01_generate_synthetic_orgs import run as run_step_01
from scripts.demo_02_translate_csf_to_mitigation import run as run_step_02
from scripts.demo_03_train_vomm import run as run_step_03
from scripts.demo_04_train_dqn_smoke import run as run_step_04
from scripts.demo_05_reconstruct_attack_paths import run as run_step_05
from scripts.demo_06_optimize_mitigation_plan import run as run_step_06
from scripts.demo_07_generate_paper_figures import run as run_step_07

REPO_ROOT = Path(__file__).resolve().parent

def main():
    manifest = []

    print("\n[1/7] Generating synthetic organization samples...")
    manifest.append(run_step_01(num_orgs=10))

    print("\n[2/7] Translating CSF practice maturity to mitigation maturity...")
    manifest.append(run_step_02())

    print("\n[3/7] Training demo VOMM from sample ATT&CK flows...")
    manifest.append(run_step_03())

    print("\n[4/7] Running short DQN training smoke test...")
    manifest.append(run_step_04(episodes=100))

    print("\n[5/7] Reconstructing attack paths with pretrained VOMM and pretrained DQN...")
    manifest.append(run_step_05())

    print("\n[6/7] Optimizing mitigation plan...")
    manifest.append(run_step_06())

    print("\n[7/7] Generating figures...")
    manifest.append(run_step_07())

    manifest_path = REPO_ROOT / "results" / "reviewer_demo_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nReviewer demo complete.")
    print(f"Manifest written to: {manifest_path}")

if __name__ == "__main__":
    main()