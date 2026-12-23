from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONCORDANCE = RESULTS / "donor_acute_chronic_concordance_v1.tsv"
OUTPUT_TSV = RESULTS / "cross_context_effect_difference_v1.tsv"
OUTPUT_JSON = RESULTS / "cross_context_effect_difference_summary_v1.json"


def main() -> None:
    frame = pd.read_csv(CONCORDANCE, sep="\t")
    delta = frame["log2FoldChange_acute"] - frame["log2FoldChange_chronic"]
    se_delta = np.sqrt(frame["lfcSE_acute"].pow(2) + frame["lfcSE_chronic"].pow(2))
    z = delta / se_delta
    pvalue = 2 * norm.sf(np.abs(z))
    fdr = multipletests(pvalue, method="fdr_bh")[1]

    output = frame[
        [
            "gene",
            "log2FoldChange_acute",
            "lfcSE_acute",
            "log2FoldChange_chronic",
            "lfcSE_chronic",
            "classification",
        ]
    ].copy()
    output["effect_difference_acute_minus_chronic"] = delta
    output["effect_difference_ci95_low"] = delta - 1.96 * se_delta
    output["effect_difference_ci95_high"] = delta + 1.96 * se_delta
    output["z"] = z
    output["pvalue"] = pvalue
    output["fdr"] = fdr
    output.to_csv(OUTPUT_TSV, sep="\t", index=False)

    significant = output["fdr"].lt(0.05)
    large = output["effect_difference_acute_minus_chronic"].abs().ge(1)
    summary = {
        "n_genes": int(len(output)),
        "model": "gene-wise difference of log2 fold changes",
        "standard_error": "sqrt(SE_acute^2 + SE_chronic^2)",
        "difference_fdr_below_0_05": int(significant.sum()),
        "difference_fdr_below_0_05_and_absolute_difference_ge_1": int(
            (significant & large).sum()
        ),
        "top_differences": output.loc[
            significant & large,
            [
                "gene",
                "effect_difference_acute_minus_chronic",
                "fdr",
                "classification",
            ],
        ]
        .assign(
            absolute_difference=lambda x: x[
                "effect_difference_acute_minus_chronic"
            ].abs()
        )
        .sort_values("absolute_difference", ascending=False)
        .head(20)
        .drop(columns="absolute_difference")
        .to_dict(orient="records"),
    }
    OUTPUT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
