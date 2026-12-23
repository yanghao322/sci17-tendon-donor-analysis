from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONCORDANCE = RESULTS / "donor_acute_chronic_concordance_v1.tsv"
OUTPUT = RESULTS / "cross_context_gene_property_matched_permutation_v1.json"

FDR_CUTOFF = 0.05
LFC_CUTOFF = 1.0
BASE_MEAN_CUTOFF = 20.0
PERMUTATIONS = 10_000
SEED = 20261208
STRATA = 10


def category_vector(frame: pd.DataFrame, suffix: str) -> np.ndarray:
    active = (
        frame[f"padj_{suffix}"].lt(FDR_CUTOFF)
        & frame[f"log2FoldChange_{suffix}"].abs().ge(LFC_CUTOFF)
        & frame[f"baseMean_{suffix}"].ge(BASE_MEAN_CUTOFF)
    )
    category = np.zeros(len(frame), dtype=np.int8)
    category[
        active & frame[f"log2FoldChange_{suffix}"].gt(0).to_numpy()
    ] = 1
    category[
        active & frame[f"log2FoldChange_{suffix}"].lt(0).to_numpy()
    ] = 2
    return category


def overlap_counts(
    acute_category: np.ndarray,
    chronic_category: np.ndarray,
) -> tuple[int, int]:
    acute_active = acute_category != 0
    chronic_active = chronic_category != 0
    any_direction = int((acute_active & chronic_active).sum())
    same_direction = int((acute_category == chronic_category)[acute_active & chronic_active].sum())
    return any_direction, same_direction


def main() -> None:
    frame = pd.read_csv(CONCORDANCE, sep="\t")
    acute_category = category_vector(frame, "acute")
    chronic_category = category_vector(frame, "chronic")

    # A platform-neutral gene property: mean within-dataset expression percentile.
    acute_rank = frame["baseMean_acute"].rank(pct=True, method="average")
    chronic_rank = frame["baseMean_chronic"].rank(pct=True, method="average")
    frame["joint_expression_percentile"] = (acute_rank + chronic_rank) / 2.0
    frame["expression_stratum"] = pd.qcut(
        frame["joint_expression_percentile"].rank(method="first"),
        q=STRATA,
        labels=False,
    ).astype(int)

    observed_any, observed_same = overlap_counts(acute_category, chronic_category)
    rng = np.random.default_rng(SEED)
    null_any = np.empty(PERMUTATIONS, dtype=np.int32)
    null_same = np.empty(PERMUTATIONS, dtype=np.int32)
    strata_indices = [
        np.flatnonzero(frame["expression_stratum"].to_numpy() == stratum)
        for stratum in range(STRATA)
    ]

    for iteration in range(PERMUTATIONS):
        permuted = np.zeros_like(chronic_category)
        for index in strata_indices:
            permuted[index] = rng.permutation(chronic_category[index])
        null_any[iteration], null_same[iteration] = overlap_counts(
            acute_category,
            permuted,
        )

    result = {
        "dataset": "combined donor-level concordance table",
        "n_genes": int(len(frame)),
        "thresholds": {
            "fdr": FDR_CUTOFF,
            "absolute_log2_fold_change": LFC_CUTOFF,
            "base_mean": BASE_MEAN_CUTOFF,
        },
        "matched_property": (
            "Mean of within-dataset baseMean percentiles, split into "
            f"{STRATA} equal-frequency strata"
        ),
        "permutations": PERMUTATIONS,
        "seed": SEED,
        "observed": {
            "any_direction_overlap": observed_any,
            "same_direction_overlap": observed_same,
        },
        "matched_null": {
            "any_direction_mean": float(null_any.mean()),
            "any_direction_95_percentile": float(np.percentile(null_any, 95)),
            "any_direction_empirical_p": float(
                (1 + (null_any >= observed_any).sum()) / (PERMUTATIONS + 1)
            ),
            "same_direction_mean": float(null_same.mean()),
            "same_direction_95_percentile": float(np.percentile(null_same, 95)),
            "same_direction_empirical_p": float(
                (1 + (null_same >= observed_same).sum()) / (PERMUTATIONS + 1)
            ),
        },
        "interpretation": (
            "This sensitivity preserves the marginal chronic active classes "
            "within joint expression strata. It tests whether overlap exceeds "
            "a null matched to cross-dataset expression rank, not whether the "
            "two contexts share a biological mechanism."
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
