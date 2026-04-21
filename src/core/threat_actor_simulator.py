"""
threat_actor_simulator.py

A Django-free threat actor simulator driven by a Variable Order Markov Model (VOMM/VMM).
Uses snapshot data (dicts/lists) instead of ORM querysets.

Expected snapshot shapes (minimal):
- adversary_cache items: {
    "adversary_id": "adv-1" (or "id"),
    "type": "...",
    "sophistication": int,
    "resources": [int, ...],
    "verified_techniques": ["T1059", ...]  # optional
  }

- techniques_cache items: {
    "technique_id": "T1059",
    "tactic": ["ta0002", ...] or "tactic": "ta0002",
    "attack_cost": "<enum/int/str>",
    "attack_complexity": "<enum/int/str>"
  }

- mitigation_cache items: {
    "mitigation_id": "M1037",
    "effectiveness": {
        "default": 0.33,
        "by_adversary_id": {"adv-1": 0.6, ...},
        "by_type_soph": {"ransomware:4": 0.55, ...},
        "by_type": {"ransomware": 0.5, ...},
        "by_technique": {"T1059": 0.4, ...},  # optional
        "by_adv_technique": {"adv-1:T1059": 0.7, ...}  # optional
    }
  }

- technique_mitigation_map (passed to ctor): list of edges:
  {"technique_id": "T1059", "mitigation_id": "M1037"}

You can keep your existing constants (SCALE_OPTIONS_TO_LIKELIHOOD, etc.) in your repo-local utils.py.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from src.adversary.vomm import VariableOrderMarkov

from src.core.utils import (
    SCALE_OPTIONS_TO_LIKELIHOOD,
    COST_COMPLEXITY_TO_PERCENT,
    ADVERSARY_RESOURCE_SPREAD,
    SOPHISTICATION_MULTIPLIER,
)


def _get_id(obj: Any, field: str):
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field)


def _as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    return list(x)


@dataclass
class _Move:
    """Minimal stand-in for next_move used by the environment for reconstruction."""
    technique_id: str
    attack_cost: Any
    attack_complexity: Any


class ThreatActorSimulator:
    def __init__(
        self,
        resource_amount: float,
        adversary_cache: Optional[Sequence[dict]] = None,
        mitigation_cache: Optional[Sequence[dict]] = None,
        techniques_cache: Optional[Sequence[dict]] = None,
        technique_mitigation_map: Optional[Sequence[dict]] = None,
        vmm_model_path: Union[str, Path] = "pretrained/attackflows_latest.json.gz",
        rng: Optional[random.Random] = None,
    ):
        self.rng = rng or random.Random()

        # Phase bookkeeping; None means "pre-initial access"
        self.current_phase: Optional[str] = None
        self.next_phase: Optional[str] = None

        # Track successful (unmitigated) adversary moves as "TACTIC:TECHNIQUE"
        self.successful_action_history: List[str] = []

        # Pick an adversary profile
        if not adversary_cache:
            raise ValueError("adversary_cache is required (load from snapshot adversaries.json).")
        self.adversary = self.rng.choice(_as_list(adversary_cache))

        # Technique universe + mitigation universe
        if not techniques_cache:
            raise ValueError("techniques_cache is required (load from snapshot techniques.json).")
        if not mitigation_cache:
            raise ValueError("mitigation_cache is required (load from snapshot mitigations.json).")
        if not technique_mitigation_map:
            raise ValueError("technique_mitigation_map is required (load from snapshot technique_mitigation_map.json).")

        self.techniques_cache: List[dict] = _as_list(techniques_cache)
        self.mitigations_cache: List[dict] = _as_list(mitigation_cache)

        # Defender action index -> mitigation dict
        self.int_to_mitigation: Dict[int, dict] = {i: m for i, m in enumerate(self.mitigations_cache)}

        # Technique indexing (for verified_techniques_array)
        self.technique_ids: List[str] = [_get_id(t, "technique_id") for t in self.techniques_cache]
        self.tech_to_int: Dict[str, int] = {tid: i for i, tid in enumerate(self.technique_ids)}

        # Build coverage map:
        #   technique_id -> set(mitigation_id)
        self.tech_to_mitigations: Dict[str, set] = {}
        for edge in technique_mitigation_map:
            tid = edge["technique_id"]
            mid = edge["mitigation_id"]
            self.tech_to_mitigations.setdefault(tid, set()).add(mid)

        # Convenience for checks:
        #   mitigation_id -> set(technique_id)
        self.mit_to_techniques: Dict[str, set] = {}
        for edge in technique_mitigation_map:
            tid = edge["technique_id"]
            mid = edge["mitigation_id"]
            self.mit_to_techniques.setdefault(mid, set()).add(tid)

        # Campaign gating tactic IDs
        self.impact_tactic_id = "ta0040"
        self.collection_tactic = "ta0009"
        self.exfil_tactic = "ta0010"
        self.cnc_tactic = "ta0011"
        self.initial_access_id = "ta0001"

        # Verified techniques vector (optional in snapshot)
        verified = set(self.adversary.get("verified_techniques", []) or [])
        self.verified_techniques_array = [0] * len(self.technique_ids)
        for tid in verified:
            if tid in self.tech_to_int:
                self.verified_techniques_array[self.tech_to_int[tid]] = 1

        # Budget bookkeeping
        self.budget = float(resource_amount)
        self.out_of_resources = False

        # Track which techniques were used in this episode (strings "Txxxx")
        self.techniques_used_this_episode: set = set()

        # Load VMM
        self.vomm = VariableOrderMarkov(max_order=3, min_count=1).load(path=vmm_model_path)

        # Choose first move
        self.next_move: Optional[_Move] = None
        self.use_verified_techniques_only: bool = False
        self._get_probabilistic_action()

    # -------------------------
    # Main step
    # -------------------------
    def step(self, defense: Sequence[int]) -> Tuple[int, List[int]]:
        """
        defense: MultiBinary vector of mitigations (0/1), aligned to mitigation_cache ordering.

        Returns:
          success_flag: 1 if defender stopped the technique, 0 if adversary advanced
          successful_mitigations: list of mitigation indices that successfully stopped the adversary
        """
        if self.out_of_resources:
            return 1, []

        if self.next_move is None:
            self._get_probabilistic_action()
            if self.next_move is None:
                # Nothing to do; treat as exhausted
                self.out_of_resources = True
                return 1, []

        technique_cost = self._get_technique_cost(self.next_move)

        if self.budget - technique_cost < 0:
            self.out_of_resources = True
            return 1, []

        self.budget -= technique_cost
        self._check_budget()

        successful_defense, mitigation_indices = self._defense_success(defense)

        if not successful_defense:
            # Defender failed: adversary advances and we log history
            self._add_to_action_history()

        # Choose next
        self._get_probabilistic_action()

        return (1 if successful_defense else 0), mitigation_indices

    # -------------------------
    # Defense evaluation
    # -------------------------
    def _defense_success(self, defense: Sequence[int]) -> Tuple[bool, List[int]]:
        """
        Returns True if any selected mitigation succeeds OR if technique fails on its own.
        """
        # Technique may fail due to complexity; treat as "defended" with no mitigation credit
        if not self._technique_succeeds():
            return True, []

        success = False
        successful_mitigations: List[int] = []

        next_tid = self.next_move.technique_id if self.next_move else None
        if not next_tid:
            return False, []

        for idx, action in enumerate(defense):
            if not action:
                continue

            mitigation = self.int_to_mitigation[idx]
            mid = mitigation.get("mitigation_id")

            # Mitigation must cover the technique
            if not self._mitigation_applies_to_next_move(mid, next_tid):
                continue

            percent_chance = self._lookup_mitigation_effectiveness(mitigation, next_tid)

            if self.rng.random() < percent_chance:
                success = True
                successful_mitigations.append(idx)

        return success, successful_mitigations

    def _lookup_mitigation_effectiveness(self, mitigation: dict, technique_id: str) -> float:
        """
        Snapshot-based effectiveness lookup with layered fallbacks.

        You can encode as much or as little as you want in the snapshot under:
            mitigation["effectiveness"] = {...}
        """
        eff = mitigation.get("effectiveness") or {}
        default = float(eff.get("default", 0.33))

        adv_id = self.adversary.get("adversary_id") or self.adversary.get("id") or ""
        adv_type = self.adversary.get("type")
        soph = self.adversary.get("sophistication")

        # 1) Exact adversary + technique
        key = f"{adv_id}:{technique_id}"
        v = (eff.get("by_adv_technique") or {}).get(key)
        if v is not None:
            return float(v)

        # 2) Exact adversary
        v = (eff.get("by_adversary_id") or {}).get(str(adv_id))
        if v is not None:
            return float(v)

        # 3) Type + sophistication
        if adv_type is not None and soph is not None:
            key = f"{adv_type}:{soph}"
            v = (eff.get("by_type_soph") or {}).get(key)
            if v is not None:
                return float(v)

        # 4) Technique-level (global)
        v = (eff.get("by_technique") or {}).get(technique_id)
        if v is not None:
            return float(v)

        # 5) Type-level
        if adv_type is not None:
            v = (eff.get("by_type") or {}).get(str(adv_type))
            if v is not None:
                return float(v)

        return default

    # -------------------------
    # Next move selection
    # -------------------------
    def _get_probabilistic_action(self):
        if self.has_impacted():
            self.next_move = None
            return

        options: List[Tuple[str, float]] = []
        while not options:
            completed_initial_access = self._has_completed_initial_access()
            can_impact = self._meets_impact_criteria()

            # Bias whether we restrict to verified techniques
            soph = int(self.adversary.get("sophistication", 0) or 0)
            self.use_verified_techniques_only = (np.random.randint(low=0, high=7) < soph)

            options = self._get_filtered_options(completed_initial_access, can_impact, self.use_verified_techniques_only)

        items = [o[0] for o in options if "NONE-REFERENCED" not in o[0]]
        probs = [o[1] for o in options if "NONE-REFERENCED" not in o[0]]

        # Bias toward tactics not yet achieved
        tactics_for_win = [
            self.initial_access_id,
            self.collection_tactic,
            self.cnc_tactic,
            self.exfil_tactic,
            self.impact_tactic_id,
        ]

        # History entries are stored uppercase; compare uppercase for consistency
        tactics_to_bias = []
        history = self.successful_action_history
        for tactic in tactics_for_win:
            if not any(tactic.upper() in x for x in history):
                tactics_to_bias.append(tactic)

        probs = self._bias_probability(items, probs, tactics_to_bias)

        # Sample until we find a technique that exists in our technique universe
        # Items look like "TA0001:T1190"
        choice = self.rng.choices(items, weights=probs, k=1)[0]
        tactic, technique = choice.split(":")
        tactic = tactic.lower()
        technique = technique.upper().split(".")[0]

        # Verified-only restriction (optional)
        if self.use_verified_techniques_only:
            verified = set(self.adversary.get("verified_techniques", []) or [])
            if verified and technique not in verified:
                # If we must use verified, resample a few times
                for _ in range(20):
                    choice = self.rng.choices(items, weights=probs, k=1)[0]
                    tactic, technique = choice.split(":")
                    tactic = tactic.lower()
                    technique = technique.upper().split(".")[0]
                    if technique in verified:
                        break

        # Map technique_id -> technique attributes from cache
        tmeta = self._get_technique_meta(technique)
        if tmeta is None:
            # If missing, try again next step
            self.next_move = None
            return

        self.next_phase = tactic
        self.next_move = _Move(
            technique_id=technique,
            attack_cost=tmeta.get("attack_cost"),
            attack_complexity=tmeta.get("attack_complexity"),
        )

    def _get_filtered_options(self, completed_initial_access: bool, can_impact: bool, verified_only: bool):
        options = self.model.predict_next(self.successful_action_history, topk=100)

        if not completed_initial_access:
            return [x for x in options if self.initial_access_id.upper() in x[0]]

        # Remove initial access after it has occurred
        options = [x for x in options if self.initial_access_id.upper() not in x[0]]

        # Remove impact if criteria not met
        if not can_impact:
            options = [x for x in options if self.impact_tactic_id.upper() not in x[0]]

        # Filter to verified techniques if requested and available
        if verified_only:
            verified = set(self.adversary.get("verified_techniques", []) or [])
            if verified:
                temp = []
                for seed, p in options:
                    try:
                        _, tid = seed.split(":")
                        tid = tid.upper().split(".")[0]
                        if tid in verified:
                            temp.append((seed, p))
                    except Exception:
                        continue
                if temp:
                    options = temp

        # Remove placeholders
        return [x for x in options if "NONE-REFERENCED" not in x[0]]

    # -------------------------
    # Campaign progress
    # -------------------------
    def _add_to_action_history(self):
        self.current_phase = self.next_phase

        if not self.next_move:
            return

        seed = f"{self.current_phase.upper()}:{self.next_move.technique_id.upper()}"
        self.successful_action_history.append(seed)
        self.techniques_used_this_episode.add(self.next_move.technique_id.lower())

    def has_impacted(self) -> bool:
        return self.current_phase == self.impact_tactic_id

    def _has_completed_initial_access(self) -> bool:
        return any(self.initial_access_id.upper() in x for x in self.successful_action_history)

    def _meets_impact_criteria(self) -> bool:
        # Allow impact if (Collection AND Exfil) OR C2 is done
        completed_collection = any("TA0009" in x for x in self.successful_action_history)
        completed_exfil = any("TA0010" in x for x in self.successful_action_history)
        completed_cnc = any("TA0011" in x for x in self.successful_action_history)
        return bool((completed_collection and completed_exfil) or completed_cnc)

    # -------------------------
    # Probabilities and costs
    # -------------------------
    def _bias_probability(self, items: List[str], base_probs: List[float], bias_ids: List[str]) -> List[float]:
        growth_rate = 100
        bias_strength = min(max(len(self.successful_action_history) * growth_rate, 1), 30)

        adjusted = []
        for item, p in zip(items, base_probs):
            p2 = p
            for tid in bias_ids:
                if tid.upper() in item.upper():
                    p2 *= bias_strength
            adjusted.append(p2)

        total = sum(adjusted) or 1.0
        return [p / total for p in adjusted]

    def _check_budget(self):
        self.out_of_resources = self.budget <= 0

    def _technique_succeeds(self) -> bool:
        """
        If attack_complexity is encoded as ScaleOptions in the snapshot, map it via SCALE_OPTIONS_TO_LIKELIHOOD.
        Otherwise:
          - if it's already a float in [0,1], treat it as likelihood-of-complexity and invert it
          - else fallback to 0.67 success
        """
        if not self.next_move:
            return True

        c = self.next_move.attack_complexity
        if c in SCALE_OPTIONS_TO_LIKELIHOOD:
            p_complex = SCALE_OPTIONS_TO_LIKELIHOOD[c]
            return self.rng.random() < (1 - p_complex)

        if isinstance(c, (int, float)):
            # interpret as complexity likelihood in [0,1] if plausible
            if 0.0 <= float(c) <= 1.0:
                return self.rng.random() < (1 - float(c))

        return self.rng.random() < 0.67

    def _mitigation_applies_to_next_move(self, mitigation_id: Optional[str], technique_id: str) -> bool:
        if not mitigation_id:
            return False
        return technique_id in self.mit_to_techniques.get(mitigation_id, set())

    def _get_technique_meta(self, technique_id: str) -> Optional[dict]:
        # Simple linear scan is fine for demo; if you want faster, build a dict once.
        for t in self.techniques_cache:
            if (t.get("technique_id") or "").upper() == technique_id.upper():
                return t
        return None

    def _get_technique_cost(self, next_move: _Move) -> float:
        """
        Compute a cost debit from snapshot fields using your existing lookup tables.
        Falls back safely if fields are missing.
        """
        MISSING_ATTR_DEBIT = 10.0
        DEFAULT_SPREAD = 1.0
        DEFAULT_COST_PCT = 0.20
        DEFAULT_SOPH_MULT = 1.0

        adv_type = self.adversary.get("type")
        resources = self.adversary.get("resources") or []
        soph = self.adversary.get("sophistication")

        attack_cost = next_move.attack_cost
        attack_complexity = next_move.attack_complexity

        if adv_type is None or soph is None or attack_cost is None or attack_complexity is None or not resources:
            return MISSING_ATTR_DEBIT

        # Best-effort lookups with defaults
        resource_spread = (
            ADVERSARY_RESOURCE_SPREAD.get(adv_type, {}).get(max(resources), DEFAULT_SPREAD)
            if isinstance(ADVERSARY_RESOURCE_SPREAD.get(adv_type), dict)
            else DEFAULT_SPREAD
        )

        cost_pct = (
            COST_COMPLEXITY_TO_PERCENT.get(attack_cost, {}).get(attack_complexity, DEFAULT_COST_PCT)
            if isinstance(COST_COMPLEXITY_TO_PERCENT.get(attack_cost), dict)
            else DEFAULT_COST_PCT
        )

        soph_mult = SOPHISTICATION_MULTIPLIER.get(soph, DEFAULT_SOPH_MULT)

        return (cost_pct / resource_spread) * soph_mult * 100.0

