import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_expression_matched_concordance() -> None:
    result = json.loads(
        (ROOT / "results/cross_context_gene_property_matched_permutation_v1.json").read_text()
    )
    assert result["n_genes"] == 8963
    assert result["observed"]["same_direction_overlap"] == 77
    assert result["matched_null"]["same_direction_mean"] < 20
    assert result["matched_null"]["same_direction_empirical_p"] < 0.001
