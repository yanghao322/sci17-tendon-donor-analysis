from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.power import TTestIndPower


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "small_sample_precision_v1.json"


def summarize(path: Path, dataset: str) -> dict[str, float | int | str]:
    frame = pd.read_csv(path, sep="\t")
    se = frame["lfcSE"].dropna().astype(float)
    half_width = (frame["log2FoldChange_ci95_high"] - frame["log2FoldChange_ci95_low"]).dropna() / 2
    df = 4
    cohen_d = float(
        TTestIndPower().solve_power(
            effect_size=None,
            nobs1=3,
            alpha=0.05,
            power=0.80,
            ratio=1.0,
            alternative="two-sided",
        )
    )
    # In a balanced two-sample model, the coefficient SE equals SD*sqrt(2/n).
    mde = cohen_d * se / np.sqrt(2 / 3)
    return {
        "dataset": dataset,
        "tested_genes": int(len(frame)),
        "donors_per_group": 3,
        "df": df,
        "median_lfc_se": float(se.median()),
        "median_ci95_half_width_log2": float(half_width.median()),
        "p90_ci95_half_width_log2": float(half_width.quantile(0.90)),
        "median_approximate_mde_log2_80pct_power": float(mde.median()),
        "cohen_d_equivalent_for_80pct_power": cohen_d,
        "approximation": (
            "Normal-theory approximation using reported coefficient SE and "
            "df=4; reported as a sensitivity description, not a prospective "
            "power calculation."
        ),
    }


def main() -> None:
    payload = {
        "acute": summarize(RESULTS / "donor_deseq2_acute_v1.tsv", "acute"),
        "chronic": summarize(RESULTS / "donor_deseq2_chronic_v1.tsv", "chronic"),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
