# src/analysis/attack_path_reconstructor.py
from __future__ import annotations

import numpy as np

from ..core.types import BeamNode


class AttackPathReconstructor:
    def __init__(
        self,
        *,
        env,
        agent,
        vomm,
        beam_width: int = 5,
        max_depth: int = 5,
        vomm_k: int = 6,
        max_budget_per_node: float = 100.0,
        adversaries=None,
        mitigation_maturity=None,
    ):
        self.env = env
        self.agent = agent
        self.vomm = vomm

        self.beam_width = int(beam_width)
        self.max_depth = int(max_depth)
        self.vomm_k = int(vomm_k)
        self.max_budget = float(max_budget_per_node)

        self.adversaries = adversaries or []
        self.mitigation_maturity = mitigation_maturity

        self.token_to_idx = self._build_token_mapper()
        self.root_q_values: np.ndarray | None = None
        self.root_action: np.ndarray | None = None

    def reconstruct(self, adversary_idx: int = 0) -> list[BeamNode]:
        root_obs = self.env.reset(
            adversaries=self.adversaries,
            mitigation_maturity=self.mitigation_maturity,
        )

        root_state = self.env.get_state()

        self.root_q_values = np.asarray(self.agent.q_values(root_obs), dtype=float)
        self.root_action = self._build_root_portfolio(self.root_q_values)

        beam = [
            BeamNode(
                env_state=root_state,
                obs=root_obs,
                score=0.0,
                path=[],
                depth=0,
                adversary_moves=[],
            )
        ]

        for _ in range(self.max_depth):
            candidates: list[BeamNode] = []

            for node in beam:
                if self._is_terminal(node, adversary_idx):
                    continue
                candidates.extend(self._expand(node, adversary_idx))

            if not candidates:
                break

            candidates = self._dedupe_by_attack_sequence(candidates)
            candidates.sort(key=lambda x: x.score, reverse=True)
            beam = candidates[: self.beam_width]

        beam.sort(key=lambda x: x.score, reverse=True)
        return beam

    def reconstruct_all(self) -> dict[int, list[BeamNode]]:
        """
        Reconstruct paths independently for each adversary currently loaded into
        the shared environment.
        """
        root_obs = self.env.reset(
            adversaries=self.adversaries,
            mitigation_maturity=self.mitigation_maturity,
        )
        root_state = self.env.get_state()

        self.root_q_values = np.asarray(self.agent.q_values(root_obs), dtype=float)
        self.root_action = self._build_root_portfolio(self.root_q_values)

        results: dict[int, list[BeamNode]] = {}

        for adversary_idx, adv in enumerate(self.adversaries):
            adv_id = int(getattr(adv, "id", adversary_idx))

            beam = [
                BeamNode(
                    env_state=root_state,
                    obs=root_obs,
                    score=0.0,
                    path=[],
                    depth=0,
                    adversary_moves=[],
                )
            ]

            for _ in range(self.max_depth):
                candidates: list[BeamNode] = []

                for node in beam:
                    if self._is_terminal(node, adversary_idx):
                        continue
                    candidates.extend(self._expand(node, adversary_idx))

                if not candidates:
                    break

                candidates = self._dedupe_by_attack_sequence(candidates)
                candidates.sort(key=lambda x: x.score, reverse=True)
                beam = candidates[: self.beam_width]

            beam.sort(key=lambda x: x.score, reverse=True)
            results[adv_id] = beam

        return results

    def _build_root_portfolio(self, q_values: np.ndarray) -> np.ndarray:
        idx_sorted = np.argsort(q_values)[::-1]

        action = np.zeros(len(q_values), dtype=np.int8)
        cost = 0.0

        for idx in idx_sorted:
            idx = int(idx)
            maturity = float(self.env.mitigation_maturity[idx])
            c = float(self.agent.get_cost_from_maturity(idx, maturity))

            if cost + c <= self.max_budget:
                action[idx] = 1
                cost += c

        return action

    def _expand(self, node: BeamNode, adversary_idx: int) -> list[BeamNode]:
        if self.root_action is None or self.root_q_values is None:
            return []

        children: list[BeamNode] = []
        state = node.env_state

        try:
            adv_state = state["adversaries"][adversary_idx]
        except Exception:
            return []

        history = adv_state.get("successful_action_history", []) or []
        candidates = self.vomm.predict_next(history, topk=self.vomm_k)

        for token, prob in candidates:
            tech_id = token.split(":")[-1] if ":" in str(token) else str(token)
            tech_idx = self.token_to_idx(tech_id)

            if tech_idx is None:
                continue

            action = self._select_mitigation(
                root_action=self.root_action,
                tech_idx=int(tech_idx),
            )

            step = self.env.beam_step_simulator.simulate_for_adversary(
                state=state,
                action=action,
                adversary_idx=adversary_idx,
                forced_tech_idx=int(tech_idx),
                forced_tech_probability=float(prob),
            )

            score = self._score_child(
                parent_score=float(node.score),
                reward=float(step.reward),
                probability=float(prob),
                action=action,
                attacker_advanced=bool(step.attacker_advanced),
                defense_success=bool(step.defense_success),
            )

            children.append(
                BeamNode(
                    env_state=step.state,
                    obs=step.obs,
                    score=score,
                    path=node.path + [action.copy()],
                    depth=node.depth + 1,
                    adversary_moves=node.adversary_moves
                    + ([step.adversary_technique_id] if step.adversary_technique_id else []),
                )
            )

        return children

    def _select_mitigation(self, root_action: np.ndarray, tech_idx: int) -> np.ndarray:
        action = np.zeros_like(root_action)

        try:
            candidates = self.env.world.technique_to_mitigation_idxs[int(tech_idx)]
        except Exception:
            return action

        root_candidates = [
            int(m)
            for m in candidates
            if 0 <= int(m) < len(root_action) and root_action[int(m)]
        ]

        if not root_candidates:
            return action

        if self.root_q_values is None:
            best = root_candidates[0]
        else:
            best = max(root_candidates, key=lambda m: float(self.root_q_values[int(m)]))

        action[int(best)] = 1
        return action

    def _score_child(
        self,
        *,
        parent_score: float,
        reward: float,
        probability: float,
        action: np.ndarray,
        attacker_advanced: bool,
        defense_success: bool,
    ) -> float:
        likelihood_bonus = float(np.log(max(probability, 1e-9)))
        mitigation_bonus = 0.05 * float(np.sum(action))
        advance_bonus = 0.25 if attacker_advanced else 0.0
        defense_bonus = 0.25 if defense_success else 0.0

        return float(
            parent_score
            + reward
            + likelihood_bonus
            + mitigation_bonus
            + advance_bonus
            + defense_bonus
        )

    def _build_token_mapper(self):
        mapping: dict[str, int] = {}

        for tid, idx in self.env.world.technique_id_to_idx.items():
            tid_norm = str(tid).strip().upper()
            if not tid_norm:
                continue

            mapping[tid_norm] = int(idx)
            mapping.setdefault(tid_norm.split(".")[0], int(idx))

        def resolve(token):
            if token is None:
                return None

            tok = str(token).strip().upper()
            if not tok:
                return None

            if tok in mapping:
                return mapping[tok]

            base = tok.split(".")[0]
            return mapping.get(base)

        return resolve

    def _is_terminal(self, node: BeamNode, adversary_idx: int) -> bool:
        try:
            adv_state = node.env_state["adversaries"][adversary_idx]
        except Exception:
            return False

        if adv_state.get("out_of_resources", False):
            return True

        history = adv_state.get("successful_action_history", []) or []
        return any("TA0040" in str(x).upper() for x in history)

    def _dedupe_by_attack_sequence(self, nodes: list[BeamNode]) -> list[BeamNode]:
        best_by_sequence: dict[tuple[str, ...], BeamNode] = {}

        for node in nodes:
            sig = tuple(node.adversary_moves)

            current = best_by_sequence.get(sig)
            if current is None or node.score > current.score:
                best_by_sequence[sig] = node

        return list(best_by_sequence.values())