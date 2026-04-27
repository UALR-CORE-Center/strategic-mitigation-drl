from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..adversary.attack_flow_vomm import VariableOrderMarkov
from .types import AdversaryDTO


def _ns_list(rows: list[dict]) -> list[SimpleNamespace]:
    return [SimpleNamespace(**row) for row in rows]


def _load_world_json(data_dir: str | Path) -> dict:
    data_path = Path(data_dir) / "demo_cda_world.json"
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_vomm(path: str | Path) -> VariableOrderMarkov:
    return VariableOrderMarkov.load(Path(path))


def load_demo_world(data_dir: str | Path) -> Any:
    data = _load_world_json(data_dir)

    effectiveness = {
        (
            int(row["adversary_id"]),
            int(row["technique_idx"]),
            int(row["mitigation_idx"]),
        ): float(row["effectiveness"])
        for row in data.get("effectiveness", [])
    }

    specific_technique_attrs = {
        (
            int(row["adversary_id"]),
            int(row["technique_idx"]),
        ): SimpleNamespace(**row)
        for row in data.get("specific_technique_attrs", [])
    }

    specific_mitigation_attrs = {
        (
            int(row["adversary_id"]),
            int(row["technique_idx"]),
            int(row["mitigation_idx"]),
        ): SimpleNamespace(**row)
        for row in data.get("specific_mitigation_attrs", [])
    }

    adversary_to_specific_technique_idxs = {
        int(row["adversary_id"]): tuple(int(x) for x in row["technique_idxs"])
        for row in data.get("adversary_to_specific_technique_idxs", [])
    }

    # Fallback if adversary_to_specific_technique_idxs was not exported.
    if not adversary_to_specific_technique_idxs:
        tmp: dict[int, set[int]] = {}
        for row in data.get("specific_technique_attrs", []):
            tmp.setdefault(int(row["adversary_id"]), set()).add(int(row["technique_idx"]))
        adversary_to_specific_technique_idxs = {
            adv_id: tuple(sorted(idxs))
            for adv_id, idxs in tmp.items()
        }

    return SimpleNamespace(
        mitigation_ids=data["mitigation_ids"],
        technique_ids=data["technique_ids"],
        mitigation_id_to_idx=data["mitigation_id_to_idx"],
        technique_id_to_idx=data["technique_id_to_idx"],
        technique_to_mitigation_idxs=data["technique_to_mitigation_idxs"],
        mitigation_to_technique_idxs=data["mitigation_to_technique_idxs"],
        mitigation_base_cost_percent=data["mitigation_base_cost_percent"],
        effectiveness=effectiveness,
        technique_attrs=_ns_list(data.get("technique_attrs", [])),
        mitigation_attrs=_ns_list(data.get("mitigation_attrs", [])),
        specific_technique_attrs=specific_technique_attrs,
        specific_mitigation_attrs=specific_mitigation_attrs,
        adversary_to_specific_technique_idxs=adversary_to_specific_technique_idxs,
        demo_metadata=data.get("demo_metadata", {}),
    )


def load_demo_adversaries(data_dir: str | Path, limit: int | None = None) -> list[AdversaryDTO]:
    data = _load_world_json(data_dir)
    technique_ids = data["technique_ids"]

    by_adv: dict[int, set[str]] = {}

    for row in data.get("specific_technique_attrs", []):
        adv_id = int(row["adversary_id"])
        technique_id = row.get("technique_id")

        if not technique_id:
            technique_idx = int(row["technique_idx"])
            technique_id = technique_ids[technique_idx]

        by_adv.setdefault(adv_id, set()).add(str(technique_id).upper())

    # Fallback if only adversary_to_specific_technique_idxs is present.
    for row in data.get("adversary_to_specific_technique_idxs", []):
        adv_id = int(row["adversary_id"])
        for technique_idx in row.get("technique_idxs", []):
            by_adv.setdefault(adv_id, set()).add(
                str(technique_ids[int(technique_idx)]).upper()
            )

    adversaries = [
        AdversaryDTO(
            id=adv_id,
            type=0,
            sophistication=3,
            resources=[3],
            verified_technique_ids=list(sorted(techniques)),
            rank=rank,
        )
        for rank, (adv_id, techniques) in enumerate(sorted(by_adv.items()), start=1)
    ]

    if limit is not None:
        adversaries = adversaries[:limit]

    return adversaries


def load_demo_maturity(path: str | Path, world) -> tuple[float, ...]:
    path = Path(path)

    if not path.exists():
        return tuple([0.5] * len(world.mitigation_ids))

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    maturity = data.get("mitigation_maturity", data)

    return tuple(
        float(maturity.get(mid, 0.5))
        for mid in world.mitigation_ids
    )