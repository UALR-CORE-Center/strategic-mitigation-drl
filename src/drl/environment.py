from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import copy
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.adversary.adversary_simulator.adversary_simulator_factory import build_adversary_simulator
from src.adversary.adversary_simulator.adversary_simulator_base import SimulatorMode
from .beam_step_simulator import BeamStepSimulator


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
            *,
            world,
            vomm,
            num_adversary: int,
            adversary_budget: float,
            simple_reward_shaping: bool,
    ):
        super().__init__()

        self.world = world
        self.vomm = vomm
        self.num_adversary = int(num_adversary)
        self.adversary_budget = adversary_budget
        self.simple_reward_shaping = bool(simple_reward_shaping)

        self.mitigation_ids = list(world.mitigation_ids)
        self.technique_ids = list(world.technique_ids)

        self.mitigation_count = len(self.mitigation_ids)
        self.technique_count = len(self.technique_ids)

        self.observation_space = spaces.Tuple(
            (
                spaces.Box(0.0, 1.0, shape=(self.mitigation_count,), dtype=np.float32),
                spaces.MultiBinary(self.technique_count),
            )
        )

        self.obs_n = spaces.utils.flatdim(self.observation_space)

        self.action_space = spaces.MultiBinary(self.mitigation_count)
        self.action_n = spaces.utils.flatdim(self.action_space)

        self.adversaries = []
        self.number_steps = 0
        self.mitigation_maturity = tuple([0.5] * self.mitigation_count)
        self.beam_step_simulator = BeamStepSimulator(self)

    # -------------------------
    # Observation helpers
    # -------------------------
    def _get_obs(self):
        if not self.adversaries:
            collapsed = np.zeros(self.technique_count, dtype=np.int8)
        else:
            collapsed = np.max(
                np.asarray(
                    [adv.verified_techniques_array for adv in self.adversaries],
                    dtype=np.int8,
                ),
                axis=0,
            )

        maturity = np.asarray(self.mitigation_maturity, dtype=np.float32)
        return maturity, collapsed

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
    def reset(self, seed: int = None, adversaries: Optional[list] = None, mitigation_maturity=None):
        super().reset(seed=seed)

        self.adversaries = [
            build_adversary_simulator(
                adversary=adv,
                world=self.world,
                resource_amount=self.adversary_budget,
                vomm=self.vomm,
                selection_mode=SimulatorMode.TRAINING,
            )
            for adv in adversaries
        ]

        self.number_steps = 0

        for adv in self.adversaries:
            if hasattr(adv, "techniques_used_this_episode"):
                try:
                    adv.techniques_used_this_episode.clear()
                except Exception:
                    adv.techniques_used_this_episode = set()

        if mitigation_maturity is not None:
            self.mitigation_maturity = tuple(float(x) for x in mitigation_maturity)
        elif hasattr(self.world, "mitigation_maturity"):
            self.mitigation_maturity = tuple(
                float(self.world.mitigation_maturity.get(mid, 0.5))
                for mid in self.world.mitigation_ids
            )
        else:
            self.mitigation_maturity = tuple([0.5] * self.mitigation_count)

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

        return self._get_obs(), reward_dict, done, win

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
        return len(self.world.mitigation_to_technique_idxs[mit_idx])

    def _get_number_techniques_mitigated_advanced_single(self, mit_idx: int) -> float:
        covered = self.world.mitigation_to_technique_idxs[mit_idx]

        active: set[int] = set()
        for adv in self.adversaries:
            active.update(getattr(adv, "techniques_used_this_episode", set()) or set())

        score = 0.0
        for tech_idx in covered:
            if int(tech_idx) in active:
                score += 5.0
            else:
                score += 1.0

        return score
