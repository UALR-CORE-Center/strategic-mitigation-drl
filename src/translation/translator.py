from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Dict, List, Tuple
import json


class InputScale(Enum):
    TIER_1_4 = "tier_1_4"
    LIKERT_1_5 = "likert_1_5"
    NORMALIZED_0_1 = "normalized_0_1"


@dataclass(frozen=True)
class TranslationSummary:
    practices_seen: int
    links_used: int
    mitigations_written: int


class PracticeToMitigationTranslator:
    """
    Pure-Python translator for:
        CSF practice maturity -> ATT&CK mitigation maturity

    Expected mapping JSON format:
    [
      {
        "mitigation_id": "M1036",
        "mitigation_name": "Account Use Policies",
        "csf_practice_id": "PR.AA-01",
        "relation_level": 5,
        "rationale": "..."
      },
      ...
    ]

    Expected organization format:
    {
      "org_id": 0,
      "PR.AA-01": 2,
      "PR.AA-02": 3,
      ...
    }
    """

    def __init__(
        self,
        *,
        input_scale: InputScale = InputScale.TIER_1_4,
        clamp_0_1: bool = True,
        relation_drop_threshold: float = 0.25,
        relation_rescale_after_threshold: bool = True,
        power_q: float = 3.0,
        effectiveness_beta: float = 1.0,
    ):
        self.input_scale = input_scale
        self.clamp_0_1 = clamp_0_1
        self.relation_drop_threshold = relation_drop_threshold
        self.relation_rescale_after_threshold = relation_rescale_after_threshold
        self.power_q = power_q

        # When adding released mitigation priors, set beta < 1.0.
        self.effectiveness_beta = effectiveness_beta

    def translate(
        self,
        *,
        org_practice_levels: Dict[str, float],
        mapping_records: List[dict],
        effectiveness_priors: Dict[str, float] | None = None,
    ) -> tuple[Dict[str, float], TranslationSummary]:
        """
        Returns:
            mitigation_scores, summary
        """
        practice_to_maturity = {
            str(pid): self._to_numeric_maturity(level)
            for pid, level in org_practice_levels.items()
            if pid != "org_id"
        }

        structural_inputs: Dict[str, List[Tuple[float, float]]] = {}
        links_used = 0

        for row in mapping_records:
            practice_id = str(row["csf_practice_id"])
            mitigation_id = str(row["mitigation_id"])
            relation_level = row["relation_level"]

            practice_maturity = practice_to_maturity.get(practice_id)
            if practice_maturity is None:
                continue

            relation_weight = self._effective_relation_weight(relation_level)
            if relation_weight <= 0.0:
                continue

            structural_inputs.setdefault(mitigation_id, []).append(
                (practice_maturity, relation_weight)
            )
            links_used += 1

        if effectiveness_priors is None:
            effectiveness_priors = {}

        mitigation_scores: Dict[str, float] = {}
        for mitigation_id, pairs in structural_inputs.items():
            structural_score = self._compute_structural_score(pairs)
            effectiveness_prior = self._clamp(effectiveness_priors.get(mitigation_id, 0.5))

            calibrated_score = structural_score * (
                self.effectiveness_beta
                + (1.0 - self.effectiveness_beta) * effectiveness_prior
            )

            mitigation_scores[mitigation_id] = (
                self._clamp(calibrated_score)
                if self.clamp_0_1
                else calibrated_score
            )

        summary = TranslationSummary(
            practices_seen=len(practice_to_maturity),
            links_used=links_used,
            mitigations_written=len(mitigation_scores),
        )

        return mitigation_scores, summary

    def _compute_structural_score(
        self,
        maturity_weight_pairs: List[Tuple[float, float]],
    ) -> float:
        """
        contribution_i = practice_maturity_i * relation_weight_i

        weighted power mean:
            structural = ( sum(w_i * c_i^q) / sum(w_i) )^(1/q)

        q > 1 emphasizes strong contributors.
        """
        if not maturity_weight_pairs:
            return 0.0

        q = float(self.power_q)
        if q <= 0.0 or not isfinite(q):
            raise ValueError("power_q must be a finite number > 0")

        contributions: List[float] = []
        weights: List[float] = []

        for practice_maturity, relation_weight in maturity_weight_pairs:
            if relation_weight <= 0.0:
                continue

            contribution = self._clamp(practice_maturity) * self._clamp(relation_weight)
            contributions.append(contribution)
            weights.append(relation_weight)

        if not weights or sum(weights) <= 0.0:
            return 0.0

        numerator = sum(w * (c ** q) for c, w in zip(contributions, weights))
        denominator = sum(weights)
        structural = (numerator / denominator) ** (1.0 / q)

        return self._clamp(structural)

    def _to_numeric_maturity(self, level) -> float:
        if level is None:
            return 0.0

        try:
            x = float(level)
        except (TypeError, ValueError):
            return 0.0

        if self.input_scale == InputScale.TIER_1_4:
            return self._normalize_ordinal(x, min_value=1.0, max_value=4.0)

        if self.input_scale == InputScale.LIKERT_1_5:
            return self._normalize_ordinal(x, min_value=1.0, max_value=5.0)

        if self.input_scale == InputScale.NORMALIZED_0_1:
            return self._clamp(x) if self.clamp_0_1 else x

        raise ValueError(f"Unsupported input_scale={self.input_scale!r}")

    def _normalize_ordinal(self, x: float, *, min_value: float, max_value: float) -> float:
        if max_value <= min_value:
            raise ValueError("max_value must be greater than min_value")
        normalized = (x - min_value) / (max_value - min_value)
        return self._clamp(normalized) if self.clamp_0_1 else normalized

    def _normalize_likert_1_5_zero_based(self, level) -> float:
        """
        1 -> 0.0
        2 -> 0.25
        3 -> 0.5
        4 -> 0.75
        5 -> 1.0
        """
        if level is None:
            return 0.0

        try:
            x = float(level)
        except (TypeError, ValueError):
            return 0.0

        return self._clamp((x - 1.0) / 4.0)

    def _normalize_relation_level(self, relation_level) -> float:
        return self._normalize_likert_1_5_zero_based(relation_level)

    def _effective_relation_weight(self, relation_level) -> float:
        """
        Example with threshold=0.25:
            raw 0.00 -> 0.00
            raw 0.25 -> 0.00
            raw 0.50 -> 0.33
            raw 0.75 -> 0.67
            raw 1.00 -> 1.00
        """
        raw = self._normalize_relation_level(relation_level)
        threshold = self.relation_drop_threshold

        if raw <= threshold:
            return 0.0

        if not self.relation_rescale_after_threshold:
            return raw

        return (raw - threshold) / (1.0 - threshold)

    @staticmethod
    def _clamp(x: float) -> float:
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x


def load_mapping_json(path: str | Path) -> List[dict]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError(f"Expected a list of mapping records in {path}")

    required = {"mitigation_id", "csf_practice_id", "relation_level"}
    for i, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Record {i} in {path} is not an object")
        missing = required - set(row.keys())
        if missing:
            raise ValueError(f"Record {i} in {path} missing required keys: {sorted(missing)}")

    return records