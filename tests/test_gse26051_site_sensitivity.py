import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_gse26051_site_concordance_and_composite() -> None:
    sites = pd.read_csv(
        ROOT / "results/gse26051_validation_site_concordance_v1.tsv",
        sep="\t",
    )
    assert len(sites) == 23
    assert int(sites["site_concordant"].sum()) == 4

    summary = json.loads(
        (ROOT / "results/gse26051_validation_site_composite_summary_v1.json").read_text()
    )
    assert summary["site_concordant_pairs"] == 4
    assert summary["site_discordant_pairs"] == 19
    all_pair = next(
        item for item in summary["composite_results"] if item["subset"] == "all_pairs"
    )
    site_pair = next(
        item
        for item in summary["composite_results"]
        if item["subset"] == "site_concordant"
    )
    assert 0.010 < all_pair["pvalue_two_sided"] < 0.012
    assert site_pair["pvalue_two_sided"] > 0.05
