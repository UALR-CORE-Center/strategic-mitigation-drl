# src/core/training.py
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

from src.drl.agent import Agent
from src.drl.environment import Environment
from .loaders import load_demo_world, load_demo_adversaries, load_vomm, load_demo_maturity
from .utils import set_seed


def _reward_total(reward: Any) -> float:
    if isinstance(reward, dict):
        return float(sum(reward.values()))
    return float(reward or 0.0)


def run_episode(
    *,
    episode_id: int,
    env: Environment,
    agent: Agent,
    adversaries: list[Any],
    defender_budget: int,
    max_steps: int,
    mitigation_maturity: dict[str, float] = None
) -> dict:
    agent.current_free_resources = defender_budget

    obs = env.reset(adversaries=adversaries, mitigation_maturity=mitigation_maturity)
    initial_obs = obs
    action = agent.get_action(obs, env)

    rewards = []
    total_reward = 0.0
    length = 0
    done = False
    win = False

    while not done and length < max_steps:
        next_obs, reward, done, win = env.step(action)
        rewards.append(reward)
        total_reward += _reward_total(reward)
        obs = next_obs
        length += 1

    processed = agent.preprocess([
        [initial_obs, action, rewards, obs, done, length, total_reward]
    ])

    return {
        "episode_id": episode_id,
        "processed_memory": processed,
        "total_reward": total_reward,
        "length": length,
        "win": bool(win),
        "selected_mitigations": int(sum(action)),
    }


def train_dqn_smoke(
    *,
    repo_root: Path,
    output_model_path: Path,
    vomm_model_path: Path,
    episodes: int = 25,
    max_steps: int = 20,
    num_adversaries: int = 2,
    defender_budget: int = 100,
    adversary_budget: float = 100.0,
    batch_size: int = 16,
    warm_up_size: int = 8,
    replay_every: int = 1,
    learning_rate: float = 1e-4,
    epsilon: float = 0.75,
    decay_steps: int = 25,
    action_selection: str = "greedy",
    simple_reward_shaping: bool = False,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = repo_root / "data"

    world = load_demo_world(data_dir)
    adversary_pool = load_demo_adversaries(data_dir, limit=num_adversaries)
    vomm = load_vomm(vomm_model_path)
    maturity = load_demo_maturity(
        repo_root / "results" / "translated_mitigation_maturity_demo.json",
        world,
    )

    env = Environment(
        world=world,
        vomm=vomm,
        num_adversary=num_adversaries,
        adversary_budget=adversary_budget,
        simple_reward_shaping=simple_reward_shaping,
    )

    agent = Agent(
        env=env,
        world=world,
        backup_name=None,
        resource_amount=defender_budget,
        epsilon=epsilon,
        memory_length=1_000,
        learning_rate=learning_rate,
        warm_up_size=warm_up_size,
        decay_steps=decay_steps,
        action_selection=action_selection,
    )

    rewards = []
    lengths = []
    wins = []
    selected_counts = []

    for ep in range(episodes):
        result = run_episode(
            episode_id=ep,
            env=env,
            agent=agent,
            adversaries=adversary_pool,
            defender_budget=defender_budget,
            max_steps=max_steps,
            mitigation_maturity=maturity,
        )

        agent.combine_memory(result["processed_memory"])

        if ep % replay_every == 0 and len(agent.memory) > 0:
            agent.replay(
                sample_batch_size=min(batch_size, len(agent.memory)),
                decay=True,
            )

        rewards.append(result["total_reward"])
        lengths.append(result["length"])
        wins.append(result["win"])
        selected_counts.append(result["selected_mitigations"])

    agent.brain.save(output_model_path)

    obs = env.reset(adversaries=adversary_pool)
    q_values = agent.q_values(obs)

    return {
        "status": "ok",
        "step": "dqn_training_smoke",
        "section": "5.3",
        "episodes": episodes,
        "max_steps": max_steps,
        "num_adversaries": num_adversaries,
        "defender_budget": defender_budget,
        "adversary_budget": adversary_budget,
        "learning_rate": learning_rate,
        "epsilon_final": float(agent.epsilon),
        "memory_size": len(agent.memory),
        "mitigation_count": len(world.mitigation_ids),
        "technique_count": len(world.technique_ids),
        "adversary_count": len(adversary_pool),
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "avg_length": float(np.mean(lengths)) if lengths else 0.0,
        "win_rate": float(np.mean(wins)) if wins else 0.0,
        "avg_selected_mitigations": float(np.mean(selected_counts)) if selected_counts else 0.0,
        "output_model": str(output_model_path),
        "q_value_preview": [float(x) for x in q_values[:10]],
    }