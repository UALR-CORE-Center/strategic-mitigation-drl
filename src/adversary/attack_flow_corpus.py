from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union


# -----------------------------
# Constants
# -----------------------------
ACTION_TYPES: set[str] = {"attack-action"}
OPERATOR_TYPES: set[str] = {"attack-operator", "x-af-operator"}
CONDITION_TYPES: set[str] = {"attack-condition"}
VALID_NEXT_TYPES: set[str] = ACTION_TYPES | OPERATOR_TYPES | CONDITION_TYPES

LEAF_IGNORE_TYPES: set[str] = {"tool", "attack-asset"}

TOKEN_SEP = ":"


@dataclass(frozen=True)
class LocalFlowSource:
    """
    Local source for ATT&CK Flow bundles.

    root:
        A directory containing attack-flow JSON files, or a single JSON file.
    pattern:
        Glob pattern used when root is a directory.
    """
    root: Path
    pattern: str = "*.json"


class AttackFlowCorpusLocal:
    """
    Local-file corpus for ATT&CK Flow bundles.

    Produces:
        List[Tuple[List[str], float]]
        where each item is (token_sequence, weight)

    Typical usage:
        corpus = AttackFlowCorpusLocal("data/attackflows")
        flows = corpus.collect_flows()

    Or for a single file:
        corpus = AttackFlowCorpusLocal("data/attackflows/example.json")
        flows = corpus.collect_flows()
    """

    def __init__(
        self,
        root: Union[str, Path],
        *,
        pattern: str = "*.json",
    ):
        self.source = LocalFlowSource(root=Path(root), pattern=pattern)

    def iter_bundle_paths(self) -> Iterable[Path]:
        """
        Yield JSON bundle files from a directory or a single file path.
        """
        root = self.source.root

        if root.is_file():
            if root.suffix.lower() == ".json":
                yield root
            return

        if not root.exists():
            raise FileNotFoundError(f"Attack flow path not found: {root}")

        if not root.is_dir():
            raise ValueError(f"Expected a directory or JSON file, got: {root}")

        for path in sorted(root.rglob(self.source.pattern)):
            if path.is_file() and path.suffix.lower() == ".json":
                yield path

    def collect_flows(
        self,
        *,
        min_len: int = 2,
        normalize_per_bundle: bool = True,
        max_bundles: Optional[int] = None,
    ) -> List[Tuple[List[str], float]]:
        """
        Read bundles from local disk and aggregate weighted token sequences.

        Args:
            min_len:
                Minimum token length for a path to be included.
            normalize_per_bundle:
                If True, each bundle contributes total weight 1.0.
            max_bundles:
                Optional cap for quick testing.

        Returns:
            List of (token_sequence, weight).
        """
        all_flows: List[Tuple[List[str], float]] = []
        processed = 0

        for path in self.iter_bundle_paths():
            if max_bundles is not None and processed >= max_bundles:
                break

            try:
                raw = path.read_bytes()
                bundle = load_attack_flow_bundle_bytes(raw)
                bundle_flows = extract_flows_from_bundle_dict(bundle, min_len=min_len)

                if normalize_per_bundle:
                    bundle_flows = normalise(bundle_flows)

                all_flows.extend(bundle_flows)
                processed += 1

            except Exception as exc:
                print(f"[warn] Skipping {path}: {exc}")

        return all_flows


def load_attack_flow_bundle_bytes(raw: bytes) -> dict:
    """
    Parse ATT&CK Flow JSON bytes into a plain Python dict.

    This intentionally avoids STIX object hydration because custom ATT&CK Flow
    objects may otherwise remain raw dicts and break downstream graph handling.
    """
    text = raw.decode("utf-8")
    payload = json.loads(text)

    if not isinstance(payload, dict):
        raise ValueError("Expected top-level JSON object for attack flow bundle")

    if payload.get("type") != "bundle":
        raise ValueError(f"Expected STIX bundle, got type={payload.get('type')!r}")

    if "objects" not in payload or not isinstance(payload["objects"], list):
        raise ValueError("Bundle missing 'objects' list")

    return payload


def lookup_external_id(node: dict, node_map: Dict[str, dict]) -> Optional[str]:
    """
    Extract external ID from a referenced node, preferring MITRE external references.
    """
    if not isinstance(node, dict):
        return None

    for ref in node.get("external_references", []):
        if not isinstance(ref, dict):
            continue
        if str(ref.get("source_name", "")).startswith("mitre"):
            return ref.get("external_id")
    return None


def action_token(action: dict, node_map: Dict[str, dict]) -> Tuple[str, float]:
    """
    Construct token '{tactic_id}:{technique_id}' and return (token, certainty).
    """
    tactic_node = node_map.get(action.get("tactic_ref"), {})
    technique_node = node_map.get(action.get("technique_ref"), {})

    tactic_id = (
        action.get("tactic_id")
        or lookup_external_id(tactic_node, node_map)
        or action.get("tactic")
        or "NONE-REFERENCED"
    )
    tech_id = (
        action.get("technique_id")
        or lookup_external_id(technique_node, node_map)
        or action.get("technique")
        or "NONE-REFERENCED"
    )

    certainty = float(action.get("certainty", 1.0))
    return f"{str(tactic_id).upper()}{TOKEN_SEP}{str(tech_id).upper()}", certainty


def build_node_map(bundle: dict) -> Dict[str, dict]:
    """
    Build id -> object map for all objects in the bundle.
    """
    node_map: Dict[str, dict] = {}
    for obj in bundle.get("objects", []):
        if isinstance(obj, dict) and "id" in obj:
            node_map[str(obj["id"])] = obj
    return node_map


def next_refs_for_node(node: dict) -> List[str]:
    """
    Collect next-hop refs from attack flow custom fields.
    """
    refs: List[str] = []

    for key in ("effect_refs", "asset_refs", "object_refs"):
        vals = node.get(key, [])
        if isinstance(vals, list):
            refs.extend(str(v) for v in vals)

    return refs


def extract_flows_from_bundle_dict(
    bundle: dict,
    min_len: int = 2,
) -> List[Tuple[List[str], float]]:
    """
    Extract weighted ATT&CK flows from a raw bundle dict.

    Returns:
        List[(tokens, weight)]
    """
    flows: List[Tuple[List[str], float]] = []
    node_map = build_node_map(bundle)

    def walk(node_id: str, visited: set[str]) -> List[Tuple[List[str], float]]:
        if node_id in visited:
            return []

        node = node_map.get(node_id)
        if not node:
            return []

        visited.add(node_id)
        ntype = node.get("type")

        if ntype in LEAF_IGNORE_TYPES:
            visited.remove(node_id)
            return []

        paths: List[Tuple[List[str], float]] = []

        if ntype in ACTION_TYPES:
            token, certainty = action_token(node, node_map)

            next_nodes = [
                tgt
                for tgt in next_refs_for_node(node)
                if tgt in node_map and node_map[tgt].get("type") in VALID_NEXT_TYPES
            ]

            if not next_nodes:
                paths = [([token], certainty)]
            else:
                for nxt in next_nodes:
                    for suffix_tokens, suffix_weight in walk(nxt, visited.copy()):
                        paths.append(([token] + suffix_tokens, certainty * suffix_weight))

        elif ntype in (OPERATOR_TYPES | CONDITION_TYPES):
            out_nodes = [
                tgt
                for tgt in next_refs_for_node(node)
                if tgt in node_map and node_map[tgt].get("type") in VALID_NEXT_TYPES
            ]

            if not out_nodes:
                paths = [([], 1.0)]
            else:
                for nxt in out_nodes:
                    paths.extend(walk(nxt, visited.copy()))

        visited.remove(node_id)
        return paths

    for obj in bundle.get("objects", []):
        if not isinstance(obj, dict):
            continue
        if obj.get("type") != "attack-flow":
            continue

        for start in obj.get("start_refs", []):
            start = str(start)
            if start not in node_map:
                continue

            for tokens, conf in walk(start, set()):
                if len(tokens) >= min_len:
                    flows.append((tokens, conf))

    return flows


def normalise(flows: List[Tuple[List[str], float]]) -> List[Tuple[List[str], float]]:
    """
    Normalize a bundle's flows so their weights sum to 1.
    """
    if not flows:
        return flows

    total = sum(weight for _, weight in flows)
    if total <= 0:
        return flows

    return [(tokens, weight / total) for tokens, weight in flows]