from __future__ import annotations
from enum import Enum

import random
import numpy as np

class ScaleOptions(Enum):
    VERY_LOW = 0, 'Very Low'
    LOW = 1, 'Low'
    MEDIUM = 2, 'Medium'
    HIGH = 3, 'High'
    VERY_HIGH = 4, 'Very High'


class ThreatActorSophistication(Enum):
    MINIMAL = 1, 'minimal'
    INTERMEDIATE = 2, 'intermediate'
    ADVANCED = 3, 'advanced'
    EXPERT = 4, 'expert'
    INNOVATOR = 5, 'innovator'
    STRATEGIC = 6, 'strategic'
    UNKNOWN = 7, 'unknown'


class TacticEnum(Enum):
    ATTACK_INIT = 0, 'Attack Init'
    INITIAL_ACCESS = 1, 'Initial Access'
    EXECUTION = 2, 'Execution'
    PERSISTENCE = 3, 'Persistence'
    EVASION = 4, 'Evasion'
    COMMAND_AND_CONTROL = 5, 'Command and Control'
    COLLECTION = 6, 'Collection'
    IMPACT = 7, 'Impact'


PHASE_TO_PHASE = {
    TacticEnum.ATTACK_INIT: [TacticEnum.INITIAL_ACCESS],
    TacticEnum.INITIAL_ACCESS: [TacticEnum.EXECUTION],
    TacticEnum.EXECUTION: [TacticEnum.PERSISTENCE],
    TacticEnum.PERSISTENCE: [TacticEnum.EVASION],
    TacticEnum.EVASION: [TacticEnum.COMMAND_AND_CONTROL],
    TacticEnum.COMMAND_AND_CONTROL: [TacticEnum.COLLECTION],
    TacticEnum.COLLECTION: [TacticEnum.IMPACT],
}

SCALE_OPTIONS_TO_LIKELIHOOD = {
    0: 0.1,  # VERY_LOW
    1: 0.3,  # LOW
    2: 0.5,  # MEDIUM
    3: 0.7,  # HIGH
    4: 0.9,  # VERY_HIGH
}

TECHNIQUE_SUCCESS = {
    0: 0.90,  # Very Low
    1: 0.60,  # Low
    2: 0.40,  # Medium
    3: 0.27,  # High
    4: 0.18,  # Very High
}


# We use this to calculate the "percent of budget" cost from a cost/complexity pairing for adversaries
# and cost/difficulty pairing for defender (gets scaled by maturity later)

COST_COMPLEXITY_TO_PERCENT = {
    0: {  # Very Low cost
        0: 0.05,    # Very Low complexity
        1: 0.0875,
        2: 0.125,
        3: 0.1625,
        4: 0.20,
    },
    1: {  # Low cost
        0: 0.0875,
        1: 0.125,
        2: 0.1625,
        3: 0.20,
        4: 0.275,
    },
    2: {  # Medium cost
        0: 0.125,
        1: 0.1625,
        2: 0.20,
        3: 0.275,
        4: 0.35,
    },
    3: {  # High cost
        0: 0.1625,
        1: 0.20,
        2: 0.275,
        3: 0.35,
        4: 0.425,
    },
    4: {  # Very High cost
        0: 0.20,
        1: 0.275,
        2: 0.35,
        3: 0.425,
        4: 0.50,
    },
}

# ADVERSARY_RESOURCE_SPREAD[type][resource] → spread factor
ADVERSARY_RESOURCE_SPREAD = {
    1: {  # Activist
        1: 0.2,
        2: 0.6,
        3: None,
        4: 1,
        5: 1,
        6: 5,
    },
    2: {  # Competitor
        1: 1,
        2: 3,
        3: None,
        4: 5,
        5: 10,
        6: 50,
    },
    3: {  # Crime Syndicate
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        6: 1,
    },
    4: {  # Criminal
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        6: 1,
    },
    5: {  # Hacker
        1: 0.1,
        2: 0.03,
        3: None,
        4: 0.05,
        5: 0.01,
        6: None,
    },
    6: {  # Nation State
        1: None,
        2: None,
        3: None,
        4: 1,
        5: 2,
        6: 10,
    },
    7: {  # Sensationalist
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: None,
        6: None,
    },
    8: {  # Spy
        1: None,
        2: None,
        3: None,
        4: 1,
        5: 2,
        6: 10,
    },
    9: {  # Terrorist
        1: 1,
        2: 3,
        3: None,
        4: 5,
        5: 10,
        6: 50,
    },
}


SOPHISTICATION_MULTIPLIER = {
    1: 0.25,  # Minimal
    2: 0.5,   # Intermediate
    3: 1.0,   # Advanced
    4: 1.25,  # Expert
    5: 1.5,   # Innovator
    6: 2.0,   # Strategic
    7: 1.0,   # Unknown
}

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass
