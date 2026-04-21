from __future__ import annotations

from pathlib import Path
import argparse
import json

from src.translation.translator import (
    PracticeToMitigationTranslator,
    InputScale,
    load_mapping_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(
    input_org_path: str | Path | None = None,
    output_path: str | Path | None = None,
    mapping_path: str | Path | None = None,
    org_index: int = 0,
) -> dict:
    """
    Reviewer demo: translate one synthetic organization's CSF practice tiers
    into ATT&CK mitigation maturity, aligned with Section 4.1.
    """

    if input_org_path is None:
        input_org_path = REPO_ROOT / "results" / "synthetic_org_tiers" / "10_synthetic_org_tiers_demo.json"
    else:
        input_org_path = Path(input_org_path)

    if mapping_path is None:
        mapping_path = REPO_ROOT / "data" / "nist_csf_2_0_mitigation_mappings.json"
    else:
        mapping_path = Path(mapping_path)

    if output_path is None:
        output_path = REPO_ROOT / "results" / "translated_mitigation_maturity_demo.json"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_org_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        org_record = payload[org_index]
    else:
        org_record = payload

    mapping_records = load_mapping_json(mapping_path)

    translator = PracticeToMitigationTranslator(
        input_scale=InputScale.TIER_1_4,
        effectiveness_beta=1.0,  # structural only in demo path
    )

    scores, summary = translator.translate(
        org_practice_levels=org_record,
        mapping_records=mapping_records,
    )

    output = {
        "org_id": org_record.get("org_id"),
        "mitigation_maturity": scores,
        "summary": {
            "practices_seen": summary.practices_seen,
            "links_used": summary.links_used,
            "mitigations_written": summary.mitigations_written,
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    preview = list(scores.items())[:10]

    return {
        "status": "ok",
        "step": "csf_to_mitigation_translation",
        "section": "4.1",
        "input_org": str(input_org_path),
        "mapping": str(mapping_path),
        "output": str(output_path),
        "org_id": org_record.get("org_id"),
        "summary": output["summary"],
        "preview": preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate one synthetic org's CSF practice levels to mitigation maturity."
    )
    parser.add_argument("--input-org", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--mapping", default=None)
    parser.add_argument("--org-index", type=int, default=0)
    args = parser.parse_args()

    result = run(
        input_org_path=args.input_org,
        output_path=args.output,
        mapping_path=args.mapping,
        org_index=args.org_index,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()