# src/adversary/adversary_simulator/adversary_simulator_base.py

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

from ...core.utils import (
    ScaleOptions,
    ThreatActorSophistication,
    ADVERSARY_RESOURCE_SPREAD,
    COST_COMPLEXITY_TO_PERCENT,
    SCALE_OPTIONS_TO_LIKELIHOOD,
    SOPHISTICATION_MULTIPLIER,
)
from ...core.types import AdversaryDTO, CDAWorld
from ..attack_flow_vomm import VariableOrderMarkov


class SimulatorMode(str, Enum):
    TRAINING = "training"
    RECONSTRUCTION = "reconstruction"


class BaseAdversarySimulator(ABC):
    def __init__(
        self,
        *,
        adversary: AdversaryDTO,
        world: CDAWorld,
        resource_amount: float,
        vomm: VariableOrderMarkov,
        observed_technique_bias: float = 2.0,
        inject_missing_observed: bool = True,
        observed_fallback_prob: float = 0.01,
        completion_bias_strength: float = 3.0,
    ):
        self.impact_tactic_id = "ta0040"
        self.collection_tactic = "ta0009"
        self.exfil_tactic = "ta0010"
        self.cnc_tactic = "ta0011"
        self.initial_access_id = "ta0001"

        self.tactics_for_win = [
            self.initial_access_id,
            self.collection_tactic,
            self.cnc_tactic,
            self.exfil_tactic,
            self.impact_tactic_id,
        ]

        self.adversary = adversary
        self.world = world
        self.vomm = vomm

        self.budget = resource_amount
        self.out_of_resources = False

        self.observed_technique_bias = float(observed_technique_bias)
        self.inject_missing_observed = bool(inject_missing_observed)
        self.observed_fallback_prob = float(observed_fallback_prob)
        self.completion_bias_strength = float(completion_bias_strength)

        self.current_phase = None
        self.successful_action_history: list[str] = []
        self.next_tech_idx: int | None = None
        self.next_tech_probability: float = 0.0
        self.next_phase: str | None = None
        self.use_verified_techniques_only = False
        self.techniques_used_this_episode: set[int] = set()

        self.verified_techniques_array = [0] * len(world.technique_ids)
        self.verified_technique_count_in_world = 0

        for tid in adversary.verified_technique_ids:
            idx = world.technique_id_to_idx.get(str(tid).upper())
            if idx is not None:
                self.verified_techniques_array[idx] = 1
                self.verified_technique_count_in_world += 1

        self.observed_technique_idxs = {
            idx for idx, flag in enumerate(self.verified_techniques_array) if flag
        }

        self.vomm_only_mode = self.verified_technique_count_in_world == 0
        if self.vomm_only_mode:
            print(
                "Adversary %s has no verified techniques in the CDA world. "
                "Simulator will use generic VOMM-only sampling.",
                getattr(self.adversary, "id", "unknown"),
            )

        self.select_next_action()

    # -------------------------------------------------------------------------
    # Main step logic
    # -------------------------------------------------------------------------

    def step(self, defense):
        if self.out_of_resources:
            return True, []

        if self.next_tech_idx is None:
            self.select_next_action()
            if self.next_tech_idx is None:
                self.out_of_resources = True
                return True, []

        technique_cost = self._get_technique_cost(self.next_tech_idx)

        if self.budget - technique_cost < 0:
            self.out_of_resources = True
            return True, []

        self.budget -= technique_cost
        self._check_budget()

        successful_defense, mitigation_idxs = self._defense_success(defense)

        if not successful_defense:
            self._add_to_action_history()

        self.select_next_action()
        return successful_defense, mitigation_idxs

    def select_next_action(self):
        if self.has_impacted():
            return

        completed_initial_access, can_impact, options = self._prepare_action_context()
        self._select_next_action_impl(
            completed_initial_access=completed_initial_access,
            can_impact=can_impact,
            options=options,
        )

    @abstractmethod
    def _select_next_action_impl(
        self,
        *,
        completed_initial_access: bool,
        can_impact: bool,
        options,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def _defense_success(self, defense):
        raise NotImplementedError

    @abstractmethod
    def _technique_succeeds(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def _fallback_action_from_world(
        self,
        completed_initial_access: bool,
        can_impact: bool,
    ) -> None:
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Shared action context and option shaping
    # -------------------------------------------------------------------------

    def _prepare_action_context(self):
        completed_initial_access = self._has_completed_initial_access()
        can_impact = self._meets_impact_criteria()

        options = self._get_filtered_options(
            completed_initial_access=completed_initial_access,
            can_impact=can_impact,
            verified_only=False,
        )
        return completed_initial_access, can_impact, options

    def _augment_with_observed_techniques(
        self,
        options,
        *,
        completed_initial_access: bool,
        can_impact: bool,
    ):
        option_map = {}
        for label, p in options or []:
            option_map[label] = float(p)

        for label, p in list(option_map.items()):
            tech_idx = self._label_to_world_tech_idx(label)
            if tech_idx is not None and tech_idx in self.observed_technique_idxs:
                option_map[label] = float(p) * self.observed_technique_bias

        if self.inject_missing_observed and self.observed_technique_idxs:
            for tech_idx in self.observed_technique_idxs:
                if not self._technique_allowed_in_state(
                    tech_idx,
                    completed_initial_access=completed_initial_access,
                    can_impact=can_impact,
                ):
                    continue

                label = self._world_tech_idx_to_label(tech_idx)
                if label is None:
                    continue

                if label not in option_map:
                    option_map[label] = self.observed_fallback_prob

        if not option_map:
            return []

        total = sum(max(p, 0.0) for p in option_map.values())
        if total <= 0:
            uniform = 1.0 / len(option_map)
            return [(label, uniform) for label in option_map.keys()]

        return [
            (label, max(prob, 0.0) / total)
            for label, prob in option_map.items()
        ]

    def _get_filtered_options(
        self,
        *,
        completed_initial_access: bool,
        can_impact: bool,
        verified_only: bool,
    ):
        options = self.vomm.predict_next(self.successful_action_history, topk=100)
        if not options:
            return []

        if not completed_initial_access:
            options = [x for x in options if self.initial_access_id.upper() in x[0]]
            return [x for x in options if "NONE-REFERENCED" not in x[0]]

        options = [x for x in options if self.initial_access_id.upper() not in x[0]]

        if not can_impact:
            options = [x for x in options if self.impact_tactic_id.upper() not in x[0]]

        options = [x for x in options if "NONE-REFERENCED" not in x[0]]

        if not verified_only:
            return options

        temp_options = []
        for label, p in options:
            try:
                _, technique = label.split(":")
            except ValueError:
                continue

            tech_id = technique.lower().split(".")[0].upper()
            tech_idx = self.world.technique_id_to_idx.get(tech_id)
            if tech_idx is None:
                continue

            if self.verified_techniques_array[tech_idx] == 1:
                temp_options.append((label, p))

        return temp_options or options

    def _get_valid_candidates(self, options, *, verified_only: bool):
        valid = []

        for label, p in options:
            if "NONE-REFERENCED" in label:
                continue

            try:
                tactic, technique = label.split(":", 1)
            except ValueError:
                continue

            tech_id = technique.lower().split(".")[0].upper()
            tech_idx = self.world.technique_id_to_idx.get(tech_id)
            if tech_idx is None:
                continue

            if verified_only and not self.verified_techniques_array[tech_idx]:
                continue

            valid.append((tactic.lower(), int(tech_idx), float(p)))

        return valid

    def _set_selected_candidate(self, tactic: str, tech_idx: int, prob: float):
        self.next_phase = str(tactic)
        self.next_tech_idx = int(tech_idx)
        self.next_tech_probability = float(prob)

    def _bias_probability(
        self,
        items,
        base_probs,
        bias_ids,
        *,
        bias_strength: float,
    ):
        adjusted_probs = []

        for i, item in enumerate(items):
            p = base_probs[i]
            for bias_id in bias_ids:
                if bias_id in item.lower():
                    p *= bias_strength
            adjusted_probs.append(p)

        total = sum(adjusted_probs)
        if total <= 0:
            return [1.0 / len(adjusted_probs)] * len(adjusted_probs)

        return [p / total for p in adjusted_probs]

    def _get_missing_completion_tactics(self):
        tactics_to_bias = []

        for tactic in self.tactics_for_win:
            if not any(tactic in x.lower() for x in self.successful_action_history):
                tactics_to_bias.append(tactic)

        return tactics_to_bias

    # -------------------------------------------------------------------------
    # Technique / label conversion helpers
    # -------------------------------------------------------------------------

    def _label_to_world_tech_idx(self, label: str):
        try:
            _, technique = label.split(":", 1)
        except ValueError:
            return None

        tech_id = technique.strip().upper().split(".")[0]
        return self.world.technique_id_to_idx.get(tech_id)

    def _world_tech_idx_to_label(self, tech_idx: int):
        if tech_idx < 0 or tech_idx >= len(self.world.technique_ids):
            return None

        tech_id = self.world.technique_ids[tech_idx].strip().upper()
        attrs = self.world.technique_attrs[tech_idx]
        tactic_ids = (
            getattr(attrs, "tactic_ids", None)
            or getattr(attrs, "tactics", None)
            or []
        )
        if not tactic_ids:
            return None

        tactic_id = str(tactic_ids[0]).strip().upper()
        return f"{tactic_id}:{tech_id}"

    def _technique_allowed_in_state(
        self,
        tech_idx: int,
        *,
        completed_initial_access: bool,
        can_impact: bool,
    ) -> bool:
        attrs = self.world.technique_attrs[tech_idx]
        tactic_ids = (
            getattr(attrs, "tactic_ids", None)
            or getattr(attrs, "tactics", None)
            or []
        )
        tactic_ids_norm = {str(t).strip().upper() for t in tactic_ids}

        if not tactic_ids_norm:
            return False

        if not completed_initial_access:
            return self.initial_access_id.upper() in tactic_ids_norm

        if self.initial_access_id.upper() in tactic_ids_norm:
            return False

        if not can_impact and self.impact_tactic_id.upper() in tactic_ids_norm:
            return False

        return True

    # -------------------------------------------------------------------------
    # Shared state / progress helpers
    # -------------------------------------------------------------------------

    def _check_budget(self):
        self.out_of_resources = self.budget <= 0

    def _add_to_action_history(self):
        """
        Record the attacker step that just succeeded.

        Uses the already-selected pending move (`next_tech_idx`, `next_phase`).
        Falls back safely if phase information is missing.
        """
        if self.next_tech_idx is None:
            return

        if not (0 <= self.next_tech_idx < len(self.world.technique_ids)):
            print(
                "Skipping action history update for adversary %s: invalid next_tech_idx=%r",
                getattr(self.adversary, "id", "unknown"),
                self.next_tech_idx,
            )
            return

        # Prefer the selected phase for this move; otherwise keep current phase;
        # otherwise fall back to initial access so formatting never crashes.
        phase = self.next_phase or self.current_phase or self.initial_access_id
        phase = str(phase).strip().lower()

        tech_id = str(self.world.technique_ids[self.next_tech_idx]).strip().upper()
        seed = f"{phase.upper()}:{tech_id}"

        self.current_phase = phase
        self.successful_action_history.append(seed)
        self.techniques_used_this_episode.add(int(self.next_tech_idx))

    def has_impacted(self):
        return self.current_phase == self.impact_tactic_id

    def _has_completed_initial_access(self):
        return any(
            self.initial_access_id.upper() in x
            for x in self.successful_action_history
        )

    def _meets_impact_criteria(self):
        completed_collection = any("TA0009" in x for x in self.successful_action_history)
        completed_exfil = any("TA0010" in x for x in self.successful_action_history)
        completed_cnc = any("TA0011" in x for x in self.successful_action_history)
        return bool((completed_collection and completed_exfil) or completed_cnc)

    # -------------------------------------------------------------------------
    # Shared effectiveness / cost helpers
    # -------------------------------------------------------------------------

    def _sohpistication_to_probability(self, sophistication: int):
        return (sophistication - 1) / (ThreatActorSophistication.UNKNOWN.value - 1)

    def _scale_effectiveness_by_sohpistication_difference(
        self,
        effectiveness,
        sophistication_difference,
        perc_change=0.75,
    ):
        remainder_effectiveness = 1 - effectiveness
        if sophistication_difference > 0:
            adjustment = 1 + (perc_change ** abs(sophistication_difference))
        else:
            adjustment = perc_change ** abs(sophistication_difference)

        return min(
            effectiveness + (remainder_effectiveness * adjustment),
            SCALE_OPTIONS_TO_LIKELIHOOD[ScaleOptions.VERY_HIGH],
        )

    def _get_technique_cost(self, tech_idx: int) -> float:
        missing_attr_debit = 10.0
        default_spread = 1.0
        default_cost_pct = 0.20
        default_soph_mult = 1.0

        def _get2(mapping, k1, k2, default):
            try:
                v1 = mapping.get(k1)
                if isinstance(v1, dict):
                    return v1.get(k2, default)
            except Exception:
                pass
            return default

        adv_type = getattr(self.adversary, "type", None)
        resource = getattr(self.adversary, "resources", None) or []
        sophistication = getattr(self.adversary, "sophistication", None)

        attrs = self.world.technique_attrs[tech_idx]
        attack_cost = attrs.attack_cost
        attack_complexity = attrs.attack_complexity

        if None in (adv_type, attack_cost, attack_complexity, sophistication) or not resource:
            return missing_attr_debit

        resource_spread = _get2(
            ADVERSARY_RESOURCE_SPREAD,
            adv_type,
            max(resource),
            default_spread,
        )
        cost_pct = _get2(
            COST_COMPLEXITY_TO_PERCENT,
            attack_cost,
            attack_complexity,
            default_cost_pct,
        )
        soph_mult = SOPHISTICATION_MULTIPLIER.get(
            sophistication,
            default_soph_mult,
        )

        return (cost_pct / resource_spread) * soph_mult * 100