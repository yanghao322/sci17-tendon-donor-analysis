from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/donor_acute_chronic_concordance_v1.tsv"
OUTPUT = ROOT / "results/donor_condition_program_enrichment_v1.tsv"
RAW = ROOT / "audit/donor_enrichr_raw_v1.json"

BASE = "https://maayanlab.cloud/Enrichr"
LIBS = [
    "GO_Biological_Process_2025",
    "MSigDB_Hallmark_2020",
    "Reactome_Pathways_2024",
]
CLASSES = [
    "shared_up",
    "shared_down",
    "acute_only_up",
    "acute_only_down",
    "chronic_only_up",
    "chronic_only_down",
    "opposite_direction",
]


def add_list(
    session: requests.Session,
    genes: list[str],
    description: str,
) -> int:
    response = session.post(
        f"{BASE}/addList",
        files={
            "list": (None, "\n".join(genes)),
            "description": (None, description),
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if "userListId" not in payload:
        raise RuntimeError(f"Enrichr addList failed: {payload}")
    return int(payload["userListId"])


def enrich(
    session: requests.Session,
    user_list_id: int,
    library: str,
) -> dict:
    response = session.get(
        f"{BASE}/enrich",
        params={"userListId": user_list_id, "backgroundType": library},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": "SCI-project-17-donor/1.0"})

    validation_id = add_list(
        session,
        ["COL1A1", "COL3A1", "DCN", "POSTN"],
        "SCI17 donor-level Enrichr validation",
    )
    validation = enrich(
        session,
        validation_id,
        "GO_Biological_Process_2025",
    )
    terms = [
        row[1]
        for row in validation.get("GO_Biological_Process_2025", [])
        if len(row) > 1
    ]
    if not any(
        "extracellular matrix" in term.lower() or "collagen" in term.lower()
        for term in terms
    ):
        raise RuntimeError("Enrichr positive control did not recover ECM terms")

    frame = pd.read_csv(INPUT, sep="\t")
    rows = []
    raw = {}
    for label in CLASSES:
        genes = frame.loc[frame["classification"].eq(label), "gene"].tolist()
        if not genes:
            continue
        user_list_id = add_list(session, genes, f"SCI17 donor {label}")
        raw[label] = {}
        for library in LIBS:
            payload = enrich(session, user_list_id, library)
            raw[label][library] = payload
            for term in payload.get(library, []):
                if len(term) < 9:
                    continue
                rows.append(
                    {
                        "program": label,
                        "n_genes": len(genes),
                        "library": library,
                        "term": term[1],
                        "p_value": term[2],
                        "zscore": term[3],
                        "combined_score": term[4],
                        "overlap_genes": ",".join(term[5])
                        if isinstance(term[5], list)
                        else "",
                        "adjusted_p": term[6],
                        "odds_ratio": term[7] if len(term) > 7 else None,
                    }
                )
        print(f"{label}: {len(genes)} genes", flush=True)

    output = pd.DataFrame(rows)
    output = output[output["adjusted_p"].lt(0.05)].sort_values(
        ["program", "adjusted_p", "combined_score"],
        ascending=[True, True, False],
    )
    output.to_csv(OUTPUT, sep="\t", index=False)
    RAW.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print(f"Significant enrichment rows: {len(output)}")
    print(
        output.groupby("program")
        .head(8)[
            [
                "program",
                "library",
                "term",
                "adjusted_p",
                "overlap_genes",
            ]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
