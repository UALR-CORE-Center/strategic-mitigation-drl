from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class AdversaryDTO:
    id: int
    type: Optional[int]
    sophistication: Optional[int]
    resources: List[int]
    verified_technique_ids: List[str]
    unsafe_confidence: float = 0.0
    rank: int = 0


@dataclass(frozen=True)
class TechniqueDTO:
    id: int                       # internal integer index or DB id, but stable
    technique_id: str             # "T1059"
    tactic_id: str                # "TA0001" etc.
    attack_cost: Optional[int] = None
    attack_complexity: Optional[int] = None
    mitigation_ids: List[str] = None  # mitigation_id strings it maps to


@dataclass(frozen=True)
class MitigationDTO:
    idx: int                      # 0..N-1 for action space
    mitigation_id: str            # "M1036"


@dataclass(frozen=True)
class TechniqueAttrs:
    attack_cost: int
    attack_complexity: int
    tactic_ids: Tuple[str, ...] = ()
    tactic_names: Tuple[str, ...] = ()

@dataclass(frozen=True)
class MitigationAttrs:
    mitigation_id: str
    name: str
    cost: int
    complexity: int

@dataclass(frozen=True)
class SpecificTechniqueAttrs:
    adversary_id: int
    technique_id: str
    attack_cost: int
    attack_complexity: int
    implementation_time: int = 0
    attack_description: Optional[str] = None


@dataclass(frozen=True)
class SpecificMitigationAttrs:
    adversary_id: int
    technique_id: str
    mitigation_id: str
    cost: int
    complexity: int
    likelihood_of_remediation: float
    description: Optional[str] = None


@dataclass(frozen=True)
class CDAWorld:
    mitigation_ids: List[str]
    technique_ids: List[str]

    mitigation_id_to_idx: Dict[str, int]
    technique_id_to_idx: Dict[str, int]

    technique_to_mitigation_idxs: List[List[int]]
    mitigation_to_technique_idxs: List[List[int]]

    effectiveness: Dict[Tuple[int, int, int], float]
    mitigation_base_cost_percent: List[float]
    technique_attrs: List[TechniqueAttrs]
    mitigation_attrs: List[MitigationAttrs]

    # exact threat-intel overlays
    specific_technique_attrs: Dict[Tuple[int, int], SpecificTechniqueAttrs] = field(default_factory=dict)
    # (adversary_id, tech_idx)

    specific_mitigation_attrs: Dict[Tuple[int, int, int], SpecificMitigationAttrs] = field(default_factory=dict)
    # (adversary_id, tech_idx, mit_idx)

    adversary_to_specific_technique_idxs: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    # adversary_id -> tuple of tech_idx values


@dataclass
class SimulationStepResult:
    state: dict
    obs: tuple
    reward: float
    done: bool
    win: bool
    adversary_technique_id: Optional[str]
    defense_success: bool
    attacker_advanced: bool
    mitigation_idxs: list[int]


@dataclass
class BeamNode:
    env_state: dict
    obs: tuple
    score: float
    path: list[np.ndarray]
    depth: int
    adversary_moves: list[str] = field(default_factory=list)