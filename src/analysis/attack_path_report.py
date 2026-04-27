# src/analysis/attack_path_report.py
from __future__ import annotations

from typing import Any
import numpy as np


class AttackPathReport:
    def __init__(self, *, env, agent, world, adversaries=None):
        self.env = env
        self.agent = agent
        self.world = world
        self.adversaries = adversaries or []

    def build_results_json(self, results: dict[int, list[Any]]) -> dict:
        return {
            "adversaries": [
                self._build_adversary_json(adversary_id, beam)
                for adversary_id, beam in results.items()
            ]
        }

    def _build_adversary_json(self, adversary_id: int, beam: list[Any]) -> dict:
        best_score = max((float(getattr(n, "score", 0.0)) for n in beam), default=0.0)

        return {
            "adversary_id": int(adversary_id),
            "adversary_label": self._adversary_label(adversary_id),
            "best_score": best_score,
            "paths": [
                self._build_path_json(
                    node=node,
                    adversary_id=adversary_id,
                    rank=rank,
                )
                for rank, node in enumerate(beam or [], start=1)
            ],
        }

    def _build_path_json(self, *, node, adversary_id: int, rank: int) -> dict:
        actions = getattr(node, "path", []) or []
        moves = getattr(node, "adversary_moves", []) or []

        steps = []
        previous_action = None

        for i, technique_id in enumerate(moves, start=1):
            action = (
                np.asarray(actions[i - 1]).astype(np.int8)
                if i - 1 < len(actions)
                else np.zeros(len(self.world.mitigation_ids), dtype=np.int8)
            )

            delta_action = self._delta_action(previous_action, action)
            previous_action = action

            steps.append(
                {
                    "step_number": i,
                    "technique_id": technique_id,
                    "technique_label": self._technique_label(technique_id),
                    "technique_description": self._technique_description(technique_id),
                    "selected_mitigations": self._selected_mitigations(delta_action),
                    "covered_by_selected": self._covered_by_selected(
                        delta_action,
                        technique_id,
                    ),
                    "defender_step_cost": self._action_cost(delta_action),
                }
            )

        return {
            "rank": int(rank),
            "adversary_id": int(adversary_id),
            "score": float(getattr(node, "score", 0.0)),
            "depth": int(getattr(node, "depth", 0)),
            "budget_summary": {
                "defender_path_cost": self._path_cost(actions),
                "defender_budget_cap": float(getattr(self.agent, "max_resource", 0.0)),
                "adversary_starting_budget": float(getattr(self.env, "adversary_budget", 0.0)),
            },
            "plain_attack_sequence": [
                {
                    "step_number": i,
                    "technique_id": tid,
                    "technique_label": self._technique_label(tid),
                }
                for i, tid in enumerate(moves, start=1)
            ],
            "steps": steps,
        }

    def _selected_mitigations(self, action: np.ndarray) -> list[dict]:
        rows = []

        for idx, flag in enumerate(action):
            if not flag:
                continue

            mitigation_id = self.world.mitigation_ids[idx]
            maturity = self._maturity(idx)

            rows.append(
                {
                    "idx": int(idx),
                    "mitigation_id": mitigation_id,
                    "mitigation_label": self._mitigation_label_by_idx(idx),
                    "mitigation_description": self._mitigation_description_by_idx(idx),
                    "maturity": maturity,
                    "cost": self.agent.get_cost_from_maturity(idx, maturity),
                }
            )

        return rows

    def _covered_by_selected(self, action: np.ndarray, technique_id: str | None) -> list[dict]:
        tech_idx = self._tech_idx(technique_id)
        if tech_idx is None:
            return []

        covered = []

        for idx, flag in enumerate(action):
            if not flag:
                continue

            mapped = self.world.mitigation_to_technique_idxs[idx]
            if tech_idx not in mapped:
                continue

            mitigation_id = self.world.mitigation_ids[idx]
            covered.append(
                {
                    "idx": int(idx),
                    "mitigation_id": mitigation_id,
                    "mitigation_label": self._mitigation_label_by_idx(idx),
                    "covers_technique_id": technique_id,
                    "covers_technique_label": self._technique_label(technique_id),
                }
            )

        return covered

    def _path_cost(self, actions: list[Any]) -> float:
        total = 0.0
        previous_action = None

        for action in actions:
            action_arr = np.asarray(action).astype(np.int8)
            delta = self._delta_action(previous_action, action_arr)
            total += self._action_cost(delta)
            previous_action = action_arr

        return float(total)

    def _action_cost(self, action: np.ndarray) -> float:
        total = 0.0

        for idx, flag in enumerate(action):
            if not flag:
                continue

            maturity = self._maturity(idx)
            total += float(self.agent.get_cost_from_maturity(idx, maturity))

        return float(total)

    def _delta_action(self, previous_action, current_action: np.ndarray) -> np.ndarray:
        if previous_action is None:
            return current_action.copy()

        return np.clip(current_action - previous_action, 0, 1).astype(np.int8)

    def _maturity(self, idx: int) -> float:
        try:
            return float(self.env.mitigation_maturity[idx])
        except Exception:
            return 0.5

    def _tech_idx(self, technique_id: str | None) -> int | None:
        if not technique_id:
            return None

        norm = str(technique_id).strip().upper()
        return self.world.technique_id_to_idx.get(norm) or self.world.technique_id_to_idx.get(
            norm.split(".")[0]
        )

    def _technique_label(self, technique_id: str | None) -> str:
        idx = self._tech_idx(technique_id)
        if idx is None:
            return str(technique_id or "Unknown technique")

        attrs = self.world.technique_attrs[idx]
        name = getattr(attrs, "name", None)

        if name:
            return f"{technique_id} - {name}"

        return str(technique_id)

    def _technique_description(self, technique_id: str | None) -> str | None:
        idx = self._tech_idx(technique_id)
        if idx is None:
            return None

        attrs = self.world.technique_attrs[idx]
        return getattr(attrs, "description", None)

    def _mitigation_label_by_idx(self, idx: int) -> str:
        mitigation_id = self.world.mitigation_ids[idx]

        try:
            attrs = self.world.mitigation_attrs[idx]
            name = getattr(attrs, "name", None)
            if name:
                return f"{mitigation_id} - {name}"
        except Exception:
            pass

        return mitigation_id

    def _mitigation_description_by_idx(self, idx: int) -> str | None:
        try:
            attrs = self.world.mitigation_attrs[idx]
            return getattr(attrs, "description", None)
        except Exception:
            return None

    def _adversary_label(self, adversary_id: int) -> str:
        for adv in self.adversaries:
            if int(getattr(adv, "id", -1)) == int(adversary_id):
                name = getattr(adv, "name", None)
                return name or f"Demo Adversary {adversary_id}"

        return f"Demo Adversary {adversary_id}"