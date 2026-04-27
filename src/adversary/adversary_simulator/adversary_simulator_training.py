# src/adversary/adversary_simulator/adversary_simulator_training.py

import random

import numpy as np

from .adversary_simulator_base import BaseAdversarySimulator
from ...core.utils import SCALE_OPTIONS_TO_LIKELIHOOD


class TrainingAdversarySimulator(BaseAdversarySimulator):
    def _select_next_action_impl(
        self,
        *,
        completed_initial_access: bool,
        can_impact: bool,
        options,
    ) -> None:
        attempts = 0
        current_options = options
        use_verified_only = False

        while not current_options and attempts < 25:
            attempts += 1
            completed_initial_access = self._has_completed_initial_access()
            can_impact = self._meets_impact_criteria()

            if self.vomm_only_mode:
                use_verified_only = False
            else:
                use_verified_only = (
                    np.random.randint(low=0, high=7)
                    < int(self.adversary.sophistication or 0)
                )

            self.use_verified_techniques_only = use_verified_only

            current_options = self._get_filtered_options(
                completed_initial_access=completed_initial_access,
                can_impact=can_impact,
                verified_only=use_verified_only,
            )

        if not current_options:
            self._fallback_action_from_world(
                completed_initial_access=completed_initial_access,
                can_impact=can_impact,
            )
            return

        tech = [label for label, _ in current_options if "NONE-REFERENCED" not in label]
        prob = [p for label, p in current_options if "NONE-REFERENCED" not in label]

        if not tech:
            self._fallback_action_from_world(
                completed_initial_access=completed_initial_access,
                can_impact=can_impact,
            )
            return

        tactics_to_bias = self._get_missing_completion_tactics()
        prob = self._bias_probability(
            tech,
            prob,
            tactics_to_bias,
            bias_strength=self.completion_bias_strength,
        )

        valid_candidates = self._get_valid_candidates(
            list(zip(tech, prob)),
            verified_only=use_verified_only,
        )

        if not valid_candidates:
            self._fallback_action_from_world(
                completed_initial_access=completed_initial_access,
                can_impact=can_impact,
            )
            return

        weights = [max(p, 0.0) for _, _, p in valid_candidates]
        total = sum(weights)
        if total <= 0:
            weights = [1.0] * len(valid_candidates)
        else:
            weights = [p / total for p in weights]

        tactic, tech_idx, prob = random.choices(valid_candidates, weights=weights, k=1)[0]
        self._set_selected_candidate(tactic, tech_idx, prob)

    def _defense_success(self, defense):
        if not self._technique_succeeds():
            return True, []

        if self.next_tech_idx is None:
            return True, []

        adv_id = int(self.adversary.id)
        tech_idx = int(self.next_tech_idx)
        default_p = 0.33

        success = False
        successful_mitigations: list[int] = []

        for mit_idx, selected in enumerate(defense):
            if not selected:
                continue

            if tech_idx not in self.world.mitigation_to_technique_idxs[mit_idx]:
                continue

            p = self.world.effectiveness.get((adv_id, tech_idx, mit_idx), default_p)

            if random.random() < p:
                success = True
                successful_mitigations.append(mit_idx)

        return success, successful_mitigations

    def _technique_succeeds(self) -> bool:
        if self.next_tech_idx is None:
            return False

        attrs = self.world.technique_attrs[self.next_tech_idx]
        attack_complexity = attrs.attack_complexity

        if attack_complexity is None:
            return random.random() < 0.67

        return random.random() < (1 - self._likelihood(attack_complexity))

    def _fallback_action_from_world(
        self,
        completed_initial_access: bool,
        can_impact: bool,
    ) -> None:
        candidate_idxs = self._fallback_candidate_idxs(
            completed_initial_access=completed_initial_access,
            can_impact=can_impact,
        )

        if not candidate_idxs:
            self.next_tech_idx = 0
            self.next_phase = self.initial_access_id.lower()
            self.next_tech_probability = 0.0
            return

        chosen_idx = int(random.choice(candidate_idxs))
        self._set_fallback_choice(chosen_idx)

    def _fallback_candidate_idxs(
        self,
        *,
        completed_initial_access: bool,
        can_impact: bool,
    ) -> list[int]:
        candidate_idxs: list[int] = []

        preferred_tactics = []
        if not completed_initial_access:
            preferred_tactics = [self.initial_access_id.upper()]
        else:
            preferred_tactics = [
                self.collection_tactic.upper(),
                self.cnc_tactic.upper(),
                self.exfil_tactic.upper(),
            ]
            if can_impact:
                preferred_tactics.append(self.impact_tactic_id.upper())

        for idx, _tech_id in enumerate(self.world.technique_ids):
            attrs = self.world.technique_attrs[idx]
            tactic_ids = (
                getattr(attrs, "tactic_ids", None)
                or getattr(attrs, "tactics", None)
                or []
            )
            tactic_ids_norm = [str(t).upper() for t in tactic_ids]

            if preferred_tactics and not any(t in tactic_ids_norm for t in preferred_tactics):
                continue

            if self.use_verified_techniques_only and not self.verified_techniques_array[idx]:
                continue

            candidate_idxs.append(idx)

        if not candidate_idxs and self.use_verified_techniques_only:
            for idx, _tech_id in enumerate(self.world.technique_ids):
                attrs = self.world.technique_attrs[idx]
                tactic_ids = (
                    getattr(attrs, "tactic_ids", None)
                    or getattr(attrs, "tactics", None)
                    or []
                )
                tactic_ids_norm = [str(t).upper() for t in tactic_ids]

                if preferred_tactics and not any(t in tactic_ids_norm for t in preferred_tactics):
                    continue

                candidate_idxs.append(idx)

        if not candidate_idxs and self.world.technique_ids:
            candidate_idxs = list(range(len(self.world.technique_ids)))

        return candidate_idxs

    def _set_fallback_choice(self, chosen_idx: int) -> None:
        self.next_tech_idx = int(chosen_idx)
        self.next_tech_probability = 0.0

        attrs = self.world.technique_attrs[chosen_idx]
        tactic_ids = (
            getattr(attrs, "tactic_ids", None)
            or getattr(attrs, "tactics", None)
            or []
        )
        self.next_phase = str(tactic_ids[0]).lower() if tactic_ids else self.initial_access_id.lower()

    def _likelihood(self, attack_complexity):
        return SCALE_OPTIONS_TO_LIKELIHOOD[attack_complexity]