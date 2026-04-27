from __future__ import annotations

from pathlib import Path
import argparse
import json

from src.core.training import train_dqn_smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    parser = argparse.ArgumentParser(
        description="Train a tiny demo DQN smoke model for CDA mitigation selection."
    )

    parser.add_argument("--output", default=None)
    parser.add_argument("--vomm-model", default=None)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--num-adversaries", type=int, default=2)
    parser.add_argument("--defender-budget", type=int, default=100)
    parser.add_argument("--adversary-budget", type=float, default=100.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warm-up-size", type=int, default=8)
    parser.add_argument("--replay-every", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epsilon", type=float, default=0.75)
    parser.add_argument("--decay-steps", type=int, default=25)
    parser.add_argument("--action-selection", choices=["greedy", "knapsack"], default="greedy")
    parser.add_argument("--simple-reward-shaping", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    output = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "results" / "models" / "demo_dqn.keras"
    )

    vomm_model_path = (
        Path(args.vomm_model)
        if args.vomm_model
        else REPO_ROOT / "pretrained" / "demo_vomm.json.gz"
    )

    result = train_dqn_smoke(
        repo_root=REPO_ROOT,
        output_model_path=output,
        vomm_model_path=vomm_model_path,
        episodes=args.episodes,
        max_steps=args.max_steps,
        num_adversaries=args.num_adversaries,
        defender_budget=args.defender_budget,
        adversary_budget=args.adversary_budget,
        batch_size=args.batch_size,
        warm_up_size=args.warm_up_size,
        replay_every=args.replay_every,
        learning_rate=args.learning_rate,
        epsilon=args.epsilon,
        decay_steps=args.decay_steps,
        action_selection=args.action_selection,
        simple_reward_shaping=args.simple_reward_shaping,
        seed=args.seed,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()