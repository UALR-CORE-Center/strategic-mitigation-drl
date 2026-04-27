from __future__ import annotations

from pathlib import Path
import json
import keras

from ..drl.agent import Agent
from ..drl.environment import Environment
from src.core.loaders import (
    load_demo_world,
    load_demo_adversaries,
    load_vomm,
)
from ..analysis.attack_path_reconstructor import AttackPathReconstructor
from ..analysis.attack_path_report import AttackPathReport


def _load_mitigation_maturity(path: Path, world) -> list[float]:
    if not path.exists():
        return [0.5 for _ in world.mitigation_ids]

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    maturity = data.get("mitigation_maturity", data)

    return [
        float(maturity.get(mid, 0.5))
        for mid in world.mitigation_ids
    ]


def reconstruct_attack_paths(
    *,
    org_input_path: str | Path,
    vomm_model_path: str | Path,
    dqn_model_path: str | Path,
    beam_width: int = 5,
    max_depth: int = 6,
    vomm_k: int = 6,
    defender_budget: float = 100.0,
    adversary_budget: float = 100.0,
    num_adversaries: int = 2,
) -> dict:
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = repo_root / "data"

    world = load_demo_world(data_dir)
    adversaries = load_demo_adversaries(data_dir, limit=num_adversaries)
    vomm = load_vomm(vomm_model_path)
    mitigation_maturity = _load_mitigation_maturity(Path(org_input_path), world)

    env = Environment(
        world=world,
        vomm=vomm,
        num_adversary=len(adversaries),
        adversary_budget=adversary_budget,
        simple_reward_shaping=False,
    )

    agent = Agent(
        env=env,
        world=world,
        backup_name=None,
        resource_amount=int(defender_budget),
        epsilon=0.0,
        warm_up_size=1,
    )
    agent.brain = keras.models.load_model(dqn_model_path)

    env.reset(
        adversaries=adversaries,
        mitigation_maturity=mitigation_maturity,
    )

    reconstructor = AttackPathReconstructor(
        env=env,
        agent=agent,
        vomm=vomm,
        beam_width=beam_width,
        max_depth=max_depth,
        vomm_k=vomm_k,
        max_budget_per_node=defender_budget,
        adversaries=adversaries,
        mitigation_maturity=mitigation_maturity,
    )

    results = reconstructor.reconstruct_all()

    report = AttackPathReport(
        env=env,
        agent=agent,
        world=world,
        adversaries=adversaries,
    )

    return report.build_results_json(results)