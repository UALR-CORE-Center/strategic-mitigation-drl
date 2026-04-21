from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import copy
import json
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.core.threat_actor_simulator import ThreatActorSimulator


def _get_id(obj: Any, field: str) -> Any:
    """Support dict snapshots or lightweight objects."""
    if isinstance(obj, dict):
        return obj[field]
    return getattr(obj, field)


def _count(x: Any) -> int:
    """Support list/tuple and queryset-like objects that might have .count()."""
    if hasattr(x, "count") and callable(getattr(x, "count")):
        try:
            return int(x.count())
        except TypeError:
            pass
    return len(x)


def _as_list(x: Any) -> list:
    """Support list/tuple/queryset-like."""
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    # queryset-like: allow iteration
    return list(x)


@dataclass(frozen=True)
class EnvPaths:
    org_data_path: Path


class Environment(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        num_adversary: int,
        adversary_budget: int,
        simple_reward_shaping: bool,
        mitigations_cache: Optional[Sequence[Any]] = None,
        adversary_cache: Optional[Sequence[Any]] = None,
        technique_cache: Optional[Sequence[Any]] = None,
        technique_mitigation_map: Optional[Sequence[Dict[str, str]]] = None,
        org_data_path: Union[str, Path] = "data/org_profiles/org_data.json",
    ):
        super().__init__()

        self.num_adversary = int(num_adversary)
        self.adversary_budget = adversary_budget
        self.simple_reward_shaping = bool(simple_reward_shaping)

        if mitigations_cache is None:
            raise ValueError(
                "mitigations_cache is required for open science (load from data/snapshot/mitigations.json)."
            )
        if technique_cache is None:
            raise ValueError(
                "technique_cache is required for open science (load from data/snapshot/techniques.json)."
            )
        if technique_mitigation_map is None:
            raise ValueError(
                "technique_mitigation_map is required for open science (load from data/snapshot/technique_mitigation_map.json)."
            )
        if adversary_cache is None:
            raise ValueError(
                "adversary_cache is required for open science (load from data/snapshot/adversaries.json)."
            )

        self.mitigations_cache = _as_list(mitigations_cache)
        self.technique_cache = _as_list(technique_cache)
        self.adversary_cache = _as_list(adversary_cache)

        self.mitigation_count = _count(self.mitigations_cache)
        self.technique_count = _count(self.technique_cache)

        self.paths = EnvPaths(org_data_path=Path(org_data_path))

        # Load org maturity profiles (list of {"maturity": {mitigation_id: float}})
        if not self.paths.org_data_path.exists():
            raise FileNotFoundError(f"Org maturity file not found: {self.paths.org_data_path}")
        with self.paths.org_data_path.open("r", encoding="utf-8") as f:
            self.org_data = json.load(f)

        # Build fast lookup: mitigation_index -> set(technique_id)
        # (and mitigation_id -> index)
        self.mitigation_ids: List[str] = [_get_id(m, "mitigation_id") for m in self.mitigations_cache]
        self.technique_ids: List[str] = [_get_id(t, "technique_id") for t in self.technique_cache]

        self.mit_id_to_index: Dict[str, int] = {mid: i for i, mid in enumerate(self.mitigation_ids)}
        self.mit_index_to_techniques: List[set] = [set() for _ in range(self.mitigation_count)]

        for edge in technique_mitigation_map:
            tid = edge["technique_id"]
            mid = edge["mitigation_id"]
            mit_idx = self.mit_id_to_index.get(mid)
            if mit_idx is None:
                continue
            # only keep techniques that exist in this environment's technique set
            # (important if snapshots include more techniques than you're using in a run)
            if tid in set(self.technique_ids):
                self.mit_index_to_techniques[mit_idx].add(tid)

        # Observation and action spaces
        # Defender maturity: vector of floats in [0,1] length mitigation_count
        # Adversary profiles: tuple of arrays/lists (one per adversary) each aligned to technique_count
        #   (we keep it flexible; gym space just constrains shape/values)
        self.observation_space = spaces.Tuple(
            (
                spaces.Box(0.0, 1.0, shape=(self.mitigation_count,), dtype=np.float32),
                spaces.Tuple(
                    tuple(spaces.MultiBinary(self.technique_count) for _ in range(self.num_adversary))
                ),
            )
        )
        self.obs_n = spaces.utils.flatdim(self.observation_space)

        self.action_space = spaces.MultiBinary(self.mitigation_count)
        self.action_n = spaces.utils.flatdim(self.action_space)

        # mutable episode state
        self.adversaries: List[Any] = []
        self.number_steps: int = 0
        self.mitigation_maturity: Tuple[float, ...] = tuple([0.5] * self.mitigation_count)

    # -------------------------
    # Observation helpers
    # -------------------------
    def _get_obs(self):
        techniques = tuple(
            np.asarray(getattr(adv, "verified_techniques_array"), dtype=np.int8)
            for adv in self.adversaries
        )
        maturity = np.asarray(self.mitigation_maturity, dtype=np.float32)
        return (maturity, techniques)

    # -------------------------
    # Snapshot state helpers
    # -------------------------
    def get_state(self) -> dict:
        adversary_states = []
        for adv in self.adversaries:
            adv_state = {
                "current_phase": getattr(adv, "current_phase", None),
                "successful_action_history": copy.deepcopy(getattr(adv, "successful_action_history", [])),
                "budget": getattr(adv, "budget", None),
                "out_of_resources": getattr(adv, "out_of_resources", False),
                "techniques_used_this_episode": copy.deepcopy(getattr(adv, "techniques_used_this_episode", set())),
                "next_phase": getattr(adv, "next_phase", None),
                "verified_techniques_array": copy.deepcopy(getattr(adv, "verified_techniques_array", None)),
                "use_verified_techniques_only": getattr(adv, "use_verified_techniques_only", False),
            }

            # next_move: store the technique_id string
            nm = getattr(adv, "next_move", None)
            if nm is not None:
                # support either `.technique.technique_id` or `.technique_id`
                if hasattr(nm, "technique") and hasattr(nm.technique, "technique_id"):
                    adv_state["next_move_technique_id"] = nm.technique.technique_id
                elif hasattr(nm, "technique_id"):
                    adv_state["next_move_technique_id"] = nm.technique_id
                else:
                    adv_state["next_move_technique_id"] = None
            else:
                adv_state["next_move_technique_id"] = None

            adversary_states.append(adv_state)

        return {
            "number_steps": self.number_steps,
            "mitigation_maturity": self.mitigation_maturity,
            "adversaries": adversary_states,
        }

    def _restore_state(self, state: dict):
        self.number_steps = state["number_steps"]
        self.mitigation_maturity = state["mitigation_maturity"]

        for i, adv_state in enumerate(state["adversaries"]):
            adv = self.adversaries[i]
            adv.current_phase = adv_state["current_phase"]
            adv.successful_action_history = copy.deepcopy(adv_state["successful_action_history"])
            adv.budget = adv_state["budget"]
            adv.out_of_resources = adv_state["out_of_resources"]
            adv.techniques_used_this_episode = copy.deepcopy(adv_state["techniques_used_this_episode"])
            adv.next_phase = adv_state["next_phase"]
            adv.verified_techniques_array = copy.deepcopy(adv_state["verified_techniques_array"])
            adv.use_verified_techniques_only = adv_state["use_verified_techniques_only"]

            # NOTE: next_move restoration is intentionally conservative for portability.
            adv.next_move = None

    def simulate_step_from_state_for_adversary(self, state: dict, action, adversary_idx: int = 0):
        """
        Side-effect-free simulation of one adversary's step.

        Returns:
            (result_state, result_obs, reward, done, win, adversary_technique_id)
        """
        original_state = self.get_state()

        self._restore_state(state)
        adv = self.adversaries[adversary_idx]

        # Capture the adversary's chosen technique BEFORE the step (if available)
        adversary_technique_id = None
        nm = getattr(adv, "next_move", None)
        if nm is not None:
            if hasattr(nm, "technique") and hasattr(nm.technique, "technique_id"):
                adversary_technique_id = nm.technique.technique_id
            elif hasattr(nm, "technique_id"):
                adversary_technique_id = nm.technique_id

        success, mitigations = adv.step(action)
        self.number_steps += 1

        win = bool(getattr(adv, "out_of_resources", False))
        loss = bool(adv.has_impacted()) if hasattr(adv, "has_impacted") else False
        done = win or loss

        reward = 0.0
        if mitigations:
            reward_dict = self._get_reward(mitigations, win)
            reward = float(sum(reward_dict.values()))

        result_state = self.get_state()
        result_obs = self._get_obs()

        self._restore_state(original_state)
        return result_state, result_obs, reward, done, win, adversary_technique_id

    # -------------------------
    # Gym API
    # -------------------------
    def reset(self, seed: int = None, adversaries: Optional[list] = None):
        super().reset(seed=seed)

        if adversaries:
            self.adversaries = []
            for adv_id in adversaries:
                specific = [a for a in self.adversary_cache if _get_id(a, "id") == adv_id or _get_id(a, "adversary_id") == adv_id]
                if specific:
                    self.adversaries.append(
                        ThreatActorSimulator(
                            adversary_cache=specific,
                            mitigation_cache=self.mitigations_cache,
                            techniques_cache=self.technique_cache,
                            resource_amount=self.adversary_budget,
                        )
                    )
            self.num_adversary = len(self.adversaries)
        else:
            self.adversaries = [
                ThreatActorSimulator(
                    adversary_cache=self.adversary_cache,
                    mitigation_cache=self.mitigations_cache,
                    techniques_cache=self.technique_cache,
                    resource_amount=self.adversary_budget,
                )
                for _ in range(self.num_adversary)
            ]

        self.number_steps = 0

        for adv in self.adversaries:
            if hasattr(adv, "techniques_used_this_episode"):
                try:
                    adv.techniques_used_this_episode.clear()
                except Exception:
                    adv.techniques_used_this_episode = set()

        # Choose an org maturity profile
        org_profile = random.choice(self.org_data).get("maturity", {})

        maturity_list: List[float] = []
        for mid in self.mitigation_ids:
            val = org_profile.get(mid, None)
            if val is None:
                val = 0.5  # stable fallback for open science
            maturity_list.append(float(val))

        self.mitigation_maturity = tuple(maturity_list)
        return self._get_obs()

    def step(self, action):
        """
        Keeps your 4-tuple return for drop-in compatibility:
            obs, reward, done, win

        (Gymnasium expects 5 values, but your existing stack appears built around 4.)
        """
        # normalize action to a plain list of 0/1
        if isinstance(action, np.ndarray):
            action_vec = action.astype(int).tolist()
        else:
            action_vec = list(map(int, action))

        # advance all adversaries
        last_mitigations = []
        for adv in self.adversaries:
            success, mitigations = adv.step(action_vec)
            # we only need *some* mitigation list for reward shaping;
            # if you want per-adversary reward, aggregate here.
            if mitigations:
                last_mitigations = mitigations

        self.number_steps += 1
        win = self._check_win()
        done = win or self._check_loss()

        reward_dict = self._get_reward(last_mitigations, win) if last_mitigations else {}
        reward = float(sum(reward_dict.values())) if reward_dict else 0.0

        return self._get_obs(), reward, done, win

    # -------------------------
    # Win/Loss + reward shaping
    # -------------------------
    def _check_win(self) -> bool:
        return all(bool(getattr(adv, "out_of_resources", False)) for adv in self.adversaries)

    def _check_loss(self) -> bool:
        return any(bool(adv.has_impacted()) for adv in self.adversaries if hasattr(adv, "has_impacted"))

    def _get_reward(self, success: Iterable[int], win: bool) -> Dict[int, float]:
        """
        success is expected to be an iterable of mitigation INDICES (like your original code),
        and we return a dict {mitigation_index: reward_value}.

        Reward is based on technique coverage count:
          cummulation = 1 + 0.001 * covered_techniques_count
        """
        reward_by_mitigation: Dict[int, float] = {}
        for mit_idx in success:
            if mit_idx is None:
                continue
            mit_idx = int(mit_idx)
            if mit_idx < 0 or mit_idx >= self.mitigation_count:
                continue

            technique_score = (
                self._get_number_techniques_mitigated_single(mit_idx)
                if self.simple_reward_shaping
                else self._get_number_techniques_mitigated_advanced_single(mit_idx)
            )
            reward_by_mitigation[mit_idx] = float(1.0 + 0.001 * technique_score)
        return reward_by_mitigation

    def _get_number_techniques_mitigated_single(self, mit_idx: int) -> int:
        """Simple: count all techniques covered by this mitigation (within this env technique set)."""
        return len(self.mit_index_to_techniques[mit_idx])

    def _get_number_techniques_mitigated_advanced_single(self, mit_idx: int) -> float:
        """
        Advanced (open-science minimum): weight techniques that are *active this episode* higher.

        Original code tries to compute mitigation effectiveness using ORM tables.
        In open science we avoid that and still preserve the key idea:
        - active techniques matter more than inactive techniques.
        """
        covered = self.mit_index_to_techniques[mit_idx]

        active: set = set()
        for adv in self.adversaries:
            active.update(getattr(adv, "techniques_used_this_episode", set()) or set())

        score = 0.0
        for tid in covered:
            if tid in active:
                score += 5.0
            else:
                score += 1.0
        return score
