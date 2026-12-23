import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_small_sample_precision_summary() -> None:
    result = json.loads(
        (ROOT / "results/small_sample_precision_v1.json").read_text()
    )
    assert result["acute"]["donors_per_group"] == 3
    assert result["chronic"]["donors_per_group"] == 3
    assert 1.1 < result["acute"]["median_ci95_half_width_log2"] < 1.3
    assert 0.4 < result["chronic"]["median_ci95_half_width_log2"] < 0.6
