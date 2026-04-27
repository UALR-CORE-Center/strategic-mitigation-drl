from __future__ import annotations

from typing import Any
import numpy as np


def knapsack_01_dp(values: np.ndarray, costs: np.ndarray, budget: float, cost_granularity: int = 10):
    n = len(values)
    scaled_costs = np.rint(costs * cost_granularity).astype(int)
    scaled_budget = int(round(budget * cost_granularity))

    dp = np.zeros(scaled_budget + 1)
    keep = np.zeros((n, scaled_budget + 1), dtype=bool)

    for i in range(n):
        c = int(scaled_costs[i])
        v = float(values[i])

        for b in range(scaled_budget, c - 1, -1):
            cand = dp[b - c] + v
            if cand > dp[b]:
                dp[b] = cand
                keep[i, b] = True

    selected = np.zeros(n, dtype=bool)
    b = int(np.argmax(dp))

    for i in range(n - 1, -1, -1):
        if keep[i, b]:
            selected[i] = True
            b -= scaled_costs[i]

    return selected, float(values[selected].sum()), float(costs[selected].sum())


def extract_candidates(reconstruction: dict[str, Any]) -> list[dict[str, Any]]:
    candidates_by_key = {}

    for adv in reconstruction.get("adversaries", []):
        adversary_id = int(adv.get("adversary_id"))
        adversary_score = float(adv.get("best_score", 0.0) or 0.0)

        for path in adv.get("paths", []):
            path_score = float(path.get("score", adversary_score) or 0.0)

            for step in path.get("steps", []):
                technique_id = step.get("technique_id")
                step_number = int(step.get("step_number", 0) or 0)

                for mit in step.get("selected_mitigations", []):
                    mitigation_id = mit.get("mitigation_id")
                    if not mitigation_id or not technique_id:
                        continue

                    key = (adversary_id, technique_id, mitigation_id)

                    cost = float(mit.get("cost", 0.0) or 0.0)
                    maturity = float(mit.get("maturity", 0.5) or 0.5)

                    value = (
                        max(path_score, 0.0)
                        * (1.0 - maturity)
                        * max(1.0, float(step_number))
                    )

                    prior = candidates_by_key.get(key)
                    if prior is None:
                        candidates_by_key[key] = {
                            "candidate_key": {
                                "adversary_id": adversary_id,
                                "technique_id": technique_id,
                                "mitigation_id": mitigation_id,
                            },
                            "adversary_id": adversary_id,
                            "technique_id": technique_id,
                            "mitigation_id": mitigation_id,
                            "mitigation_idx": int(mit.get("idx", -1)),
                            "mitigation_label": mit.get("mitigation_label"),
                            "mitigation_description": mit.get("mitigation_description"),
                            "cost": cost,
                            "maturity": maturity,
                            "value": value,
                            "occurrence_count": 1,
                            "supporting_steps": [
                                {
                                    "path_rank": path.get("rank"),
                                    "step_number": step_number,
                                    "path_score": path_score,
                                }
                            ],
                        }
                    else:
                        prior["value"] += value
                        prior["occurrence_count"] += 1
                        prior["cost"] = min(prior["cost"], cost)
                        prior["supporting_steps"].append(
                            {
                                "path_rank": path.get("rank"),
                                "step_number": step_number,
                                "path_score": path_score,
                            }
                        )

    return list(candidates_by_key.values())


def optimize_mitigation_plan(
    *,
    reconstruction: dict[str, Any],
    budget: float,
    cost_granularity: int = 10,
) -> dict[str, Any]:
    candidates = extract_candidates(reconstruction)

    if not candidates:
        return {
            "budget": float(budget),
            "total_cost": 0.0,
            "total_value": 0.0,
            "budget_remaining": float(budget),
            "candidate_count": 0,
            "selected_specific_mitigations": [],
            "empty_reason": "No mitigation candidates were found in reconstructed attack paths.",
        }

    values = np.asarray([float(c["value"]) for c in candidates], dtype=float)
    costs = np.asarray([float(c["cost"]) for c in candidates], dtype=float)

    selected, total_value, total_cost = knapsack_01_dp(
        values=values,
        costs=costs,
        budget=float(budget),
        cost_granularity=cost_granularity,
    )

    selected_candidates = [
        {
            **candidates[i],
            "value": float(values[i]),
            "cost": float(costs[i]),
        }
        for i in np.where(selected)[0].tolist()
    ]

    selected_candidates.sort(
        key=lambda x: (x["value"], -x["cost"], x["occurrence_count"]),
        reverse=True,
    )

    return {
        "budget": float(budget),
        "total_cost": float(total_cost),
        "total_value": float(total_value),
        "budget_remaining": float(budget) - float(total_cost),
        "candidate_count": len(candidates),
        "selected_candidate_count": len(selected_candidates),
        "selected_specific_mitigations": selected_candidates,
        "values": values.tolist(),
        "costs": costs.tolist(),
        "cost_granularity": int(cost_granularity),
    }