# src/adversary/adversary_simulator/adversary_simulator_reconstruction.py

from .adversary_simulator_base import BaseAdversarySimulator
from ...core.utils import SCALE_OPTIONS_TO_LIKELIHOOD


class ReconstructionAdversarySimulator(BaseAdversarySimulator):
    def __init__(
        self,
        *,
        reconstruction_success_threshold: float = 0.5,
        reconstruction_technique_success_threshold: float = 0.5,
        **kwargs,
    ):
        self.reconstruction_success_threshold = float(reconstruction_success_threshold)
        self.reconstruction_technique_success_threshold = float(
            reconstruction_technique_success_threshold
        )
        super().__init__(**kwargs)

    def _select_next_action_impl(
        self,
        *,
        completed_initial_access: bool,
        can_impact: bool,
        options,
    ) -> None:
        self.use_verified_techniques_only = False

        tech = [label for label, _ in options if "NONE-REFERENCED" not in label]
        prob = [p for label, p in options if "NONE-REFERENCED" not in label]

        tactics_to_bias = self._get_missing_completion_tactics()

        if tech:
            prob = self._bias_probability(
                tech,
                prob,
                tactics_to_bias,
                bias_strength=self.completion_bias_strength,
            )
            biased_options = list(zip(tech, prob))
        else:
            biased_options = []

        biased_options = self._augment_with_observed_techniques(
            biased_options,
            completed_initial_access=completed_initial_access,
            can_impact=can_impact,
        )

        valid_candidates = self._get_valid_candidates(
            biased_options,
            verified_only=False,
        )

        if not valid_candidates:
            self._fallback_action_from_world(
                completed_initial_access=completed_initial_access,
                can_impact=can_impact,
            )
            return

        tactic, tech_idx, prob = max(
            valid_candidates,
            key=lambda item: (
                float(item[2]),
                1 if int(item[1]) in self.observed_technique_idxs else 0,
                -int(item[1]),
            ),
        )
        self._set_selected_candidate(tactic, tech_idx, prob)

    def _defense_success(self, defense):
        if not self._technique_succeeds():
            return True, []

        if self.next_tech_idx is None:
            return True, []

        adv_id = int(self.adversary.id)
        tech_idx = int(self.next_tech_idx)
        default_p = 0.33

        best_mit_idx = None
        best_p = -1.0

        for mit_idx, selected in enumerate(defense):
            if not selected:
                continue

            if tech_idx not in self.world.mitigation_to_technique_idxs[mit_idx]:
                continue

            p = float(self.world.effectiveness.get((adv_id, tech_idx, mit_idx), default_p))

            if (
                p > best_p
                or (p == best_p and best_mit_idx is not None and int(mit_idx) < int(best_mit_idx))
                or best_mit_idx is None
            ):
                best_p = p
                best_mit_idx = int(mit_idx)

        if best_mit_idx is None:
            return False, []

        if best_p >= self.reconstruction_success_threshold:
            return True, [best_mit_idx]

        return False, []

    def _technique_succeeds(self) -> bool:
        if self.next_tech_idx is None:
            return False

        attrs = self.world.technique_attrs[self.next_tech_idx]
        attack_complexity = attrs.attack_complexity

        if attack_complexity is None:
            return True

        success_p = 1 - SCALE_OPTIONS_TO_LIKELIHOOD[attack_complexity]
        return float(success_p) >= self.reconstruction_technique_success_threshold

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

        candidate_idxs = sorted(int(idx) for idx in candidate_idxs)
        observed_candidates = [idx for idx in candidate_idxs if idx in self.observed_technique_idxs]
        chosen_idx = observed_candidates[0] if observed_candidates else candidate_idxs[0]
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