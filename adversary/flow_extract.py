from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

# NOTE: Optional dependency imports are inside functions on purpose.


def collect_flows_from_attack_flow_bundles(flow_dir: Path, pattern: str = "*.json") -> List[Tuple[List[str], float]]:
    """
    Extract tokenized ATT&CK flows from attack-flow JSON bundles (optional feature).

    Requires optional dependencies:
      - networkx
      - attack_flow (attack-flow library)

    If you do not have these dependencies, use the provided sample flows:
      data/attack_flows_sample.jsonl.gz
    """
    try:
        import networkx as nx  # noqa: F401
        from attack_flow.graph import bundle_to_networkx
        from attack_flow.model import load_attack_flow_bundle
    except Exception as exc:
        raise RuntimeError(
            "Optional dependencies missing for raw flow extraction. "
            "Install extras or use the provided sample flow file in data/."
        ) from exc

    # Local imports of your extraction logic if needed:
    from adversary.flow_walk import extract_flows, normalise  # if you split further
    # If you keep extract_flows in this file, move it here instead.

    all_flows: list[tuple[list[str], float]] = []
    for bundle in flow_dir.glob(pattern):
        af = load_attack_flow_bundle(bundle)
        G = bundle_to_networkx(af)
        bundle_flows = extract_flows(G)
        bundle_flows = normalise(bundle_flows)
        all_flows.extend(bundle_flows)
    return all_flows
