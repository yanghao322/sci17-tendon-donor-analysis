import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_stretched_qc_counts():
    summary = pd.read_csv(
        ROOT / "data/processed/stretched/stretched_qc_summary_v1.tsv",
        sep="\t",
    )
    selected = summary[summary["filter"].eq("genes_ge_1400_hashed")]
    counts = {
        row["condition"]: row["cells"]
        for _, row in selected.iterrows()
    }
    assert counts == {"normal": 7064, "tendinopathy": 4152}


def test_donor_analysis_counts():
    summary = json.loads(
        (ROOT / "results/donor_analysis_summary_v1.json").read_text()
    )
    assert summary["tested_genes"] == {
        "acute": 12394,
        "chronic": 15070,
        "joined": 8963,
    }
    assert summary["significant_genes"] == {
        "acute_fdr_0_05": 967,
        "chronic_fdr_0_05": 3034,
    }
    counts = summary["classification_counts"]["lfc_1.0_fdr_0.05"]
    assert counts["shared_up"] == 30
    assert counts["shared_down"] == 47
    assert counts["acute_only_up"] == 243
    assert counts["acute_only_down"] == 263
    assert counts["chronic_only_up"] == 216
    assert counts["chronic_only_down"] == 199
    assert counts["opposite_direction"] == 10


def test_key_gene_directions():
    table = pd.read_csv(
        ROOT / "results/donor_acute_chronic_concordance_v1.tsv",
        sep="\t",
    ).set_index("gene")
    assert table.loc["POSTN", "classification"] == "shared_up"
    assert table.loc["SFRP2", "classification"] == "shared_up"
    assert table.loc["FBLN1", "classification"] == "shared_down"
    assert table.loc["CLU", "classification"] == "shared_down"
    assert table.loc["COL1A1", "classification"] == "acute_only_up"
    assert table.loc["THBS1", "classification"] == "chronic_only_up"
