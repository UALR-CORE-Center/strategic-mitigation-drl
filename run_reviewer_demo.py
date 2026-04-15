"""
run_reviewer_demo.py

Reviewer demo:
- Load snapshot data
- Create environment + agent
- Load pretrained model
- Run a few episodes
- Print mitigations selected and reconstructed attack path (TACTIC:TECHNIQUE history)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import keras

from core.environment import Environment
from core.agent import Agent


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_gz_json(path: Path):
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _pretty_mit(m: Any) -> str:
    if isinstance(m, dict):
        return m.get("mitigation_id", "<unknown>")
    return getattr(m, "mitigation_id", "<unknown>")


def run_episode(env, agent: Agent, max_steps: int) -> Dict[str, Any]:
    obs = env.reset()

    # If your env.reset() creates adversaries internally, keep it.
    # If you pass adversaries explicitly, do so in the caller.

    total_cost = 0.0
    steps = 0
    done = False
    win = False

    last_action = None

    while not done and steps < max_steps:
        action = agent.get_action(obs, env)
        last_action = action

        # Cost is derived from mitigations chosen + maturity
        for i, bit in enumerate(action):
            if bit:
                maturity = float(env.mitigation_maturity[i])
                total_cost += agent.get_cost_from_maturity(agent.mitigations_cache[i], maturity)

        obs, reward, done, win = env.step(action)
        steps += 1

    # Collect a single reconstructed path per adversary
    paths = []
    for adv in getattr(env, "adversaries", []):
        paths.append(list(getattr(adv, "successful_action_history", [])))

    selected = []
    if last_action is not None:
        selected = [i for i, b in enumerate(last_action) if b == 1]

    return {
        "win": bool(win),
        "loss": bool(done and not win),
        "episode_length": steps,
        "total_cost": float(total_cost),
        "mitigations_selected": len(selected),
        "mitigation_ids": [env.mitigation_ids[i] for i in selected] if hasattr(env, "mitigation_ids") else selected,
        "attack_paths": paths,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--num-adversaries", type=int, default=1)
    parser.add_argument("--defender-budget", type=float, default=100.0)
    parser.add_argument("--adversary-budget", type=float, default=100.0)

    parser.add_argument("--model-path", type=str, required=True)

    parser.add_argument("--org-data", type=str, default="data/org_profiles/org_data.json")
    parser.add_argument("--mitigations", type=str, default="data/snapshots/mitigations.json")
    parser.add_argument("--techniques", type=str, default="data/snapshots/techniques.json")
    parser.add_argument("--adversaries", type=str, default="data/snapshots/adversaries.json")
    parser.add_argument("--tech-mit-map", type=str, default="data/snapshots/technique_mitigation_map.json")

    parser.add_argument("--action-selection", type=str, default="greedy", choices=["greedy", "knapsack"])
    args = parser.parse_args()

    mitigations_cache = _load_json(Path(args.mitigations))
    techniques_cache = _load_json(Path(args.techniques))
    adversary_cache = _load_json(Path(args.adversaries))
    technique_mitigation_map = _load_json(Path(args.tech_mit_map))

    env = Environment(
        num_adversary=args.num_adversaries,
        adversary_budget=args.adversary_budget,
        simple_reward_shaping=True,
        mitigations_cache=mitigations_cache,
        adversary_cache=adversary_cache,
        technique_cache=techniques_cache,
        technique_mitigation_map=technique_mitigation_map,
        org_data_path=args.org_data,
    )

    # Initialize agent with caches so cost calculations work
    agent = Agent(
        env=env,
        backup_name="reviewer_demo_model",
        resource_amount=int(args.defender_budget),
        mitigations_cache=mitigations_cache,
        techniques_cache=techniques_cache,
        epsilon=0.0,
        action_selection=args.action_selection,
    )

    # Load pretrained network
    agent.brain = keras.saving.load_model(args.model_path)
    agent.epsilon = 0.0

    print("\n=== Reviewer Demo ===")
    print(f"episodes={args.episodes}  max_steps={args.max_steps}  num_adversaries={args.num_adversaries}")
    print(f"model={args.model_path}\n")

    results = []
    for ep in range(args.episodes):
        r = run_episode(env, agent, max_steps=args.max_steps)
        results.append(r)

        print(f"Episode {ep + 1}:")
        print(f"  win={r['win']}  loss={r['loss']}  length={r['episode_length']}")
        print(f"  mitigations_selected={r['mitigations_selected']}  total_cost={r['total_cost']:.2f}")
        if r["mitigation_ids"]:
            print(f"  mitigation_ids={r['mitigation_ids'][:15]}{'...' if len(r['mitigation_ids']) > 15 else ''}")

        # Print reconstructed attack path(s)
        for i, p in enumerate(r["attack_paths"]):
            if not p:
                print(f"  adversary[{i}] path=<none>")
            else:
                preview = p[:20]
                print(f"  adversary[{i}] path={preview}{'...' if len(p) > 20 else ''}")

        print("")

    # Tiny summary
    win_rate = sum(1 for r in results if r["win"]) / max(len(results), 1)
    avg_len = sum(r["episode_length"] for r in results) / max(len(results), 1)
    avg_cost = sum(r["total_cost"] for r in results) / max(len(results), 1)
    avg_mits = sum(r["mitigations_selected"] for r in results) / max(len(results), 1)

    print("Summary:")
    print(f"  win_rate={win_rate:.2%}")
    print(f"  avg_episode_length={avg_len:.2f}")
    print(f"  avg_cost={avg_cost:.2f}")
    print(f"  avg_mitigations_selected={avg_mits:.2f}")
    print("")


if __name__ == "__main__":
    main()
