import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_gse26051_validation_gene_set_and_direction() -> None:
    frame = pd.read_csv(
        RESULTS / "gse26051_validation_gene_effects_v1.tsv",
        sep="\t",
    ).set_index("gene")
    expected = {
        "POSTN": "up",
        "SFRP2": "up",
        "DCBLD2": "up",
        "FBLN1": "down",
        "CLU": "down",
        "COMP": "down",
        "THBS4": "down",
    }
    assert frame.index.tolist() == list(expected)
    assert frame["expected_direction"].to_dict() == expected
    assert int(frame["direction_concordant"].sum()) == 5
    assert frame.loc["POSTN", "paired_log2_difference"] > 0
    assert frame.loc["DCBLD2", "paired_log2_difference"] > 0
    assert frame.loc["SFRP2", "direction_concordant"] == False
    assert frame.loc["COMP", "direction_concordant"] == False


def test_gse26051_validation_summary() -> None:
    summary = json.loads(
        (RESULTS / "gse26051_validation_summary_v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["dataset"] == "GSE26051"
    assert summary["n_pairs"] == 23
    assert summary["direction_concordant_genes"] == 5
    assert 0.010 < summary["panel_score_pvalue_two_sided"] < 0.012
    assert summary["genes_fdr_below_0_05_two_sided"] == 2
