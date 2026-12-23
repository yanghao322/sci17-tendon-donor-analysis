from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONCORDANCE = RESULTS / "donor_acute_chronic_concordance_v1.tsv"
OUTPUT = RESULTS / "cross_context_concordance_test_v1.json"

FDR_CUTOFF = 0.05
LFC_CUTOFF = 1.0
BASE_MEAN_CUTOFF = 20.0
PERMUTATIONS = 10_000
BOOTSTRAPS = 1_000
SEED = 20261208


def active_direction(
    frame: pd.DataFrame,
    suffix: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active = (
        frame[f"padj_{suffix}"].lt(FDR_CUTOFF)
        & frame[f"log2FoldChange_{suffix}"].abs().ge(LFC_CUTOFF)
        & frame[f"baseMean_{suffix}"].ge(BASE_MEAN_CUTOFF)
    ).to_numpy()
    up = active & frame[f"log2FoldChange_{suffix}"].gt(0).to_numpy()
    down = active & frame[f"log2FoldChange_{suffix}"].lt(0).to_numpy()
    return active, up, down


def overlap_statistics(
    acute_active: np.ndarray,
    acute_up: np.ndarray,
    acute_down: np.ndarray,
    chronic_active: np.ndarray,
    chronic_up: np.ndarray,
    chronic_down: np.ndarray,
) -> tuple[int, int]:
    any_direction = int((acute_active & chronic_active).sum())
    same_direction = int(
        ((acute_up & chronic_up) | (acute_down & chronic_down)).sum()
    )
    return any_direction, same_direction


def bootstrap_spearman_ci(
    acute_lfc: np.ndarray,
    chronic_lfc: np.ndarray,
    rng: np.random.Generator,
) -> list[float]:
    values = []
    n = len(acute_lfc)
    for _ in range(BOOTSTRAPS):
        index = rng.integers(0, n, n)
        values.append(
            spearmanr(
                acute_lfc[index],
                chronic_lfc[index],
            ).statistic
        )
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def main() -> None:
    frame = pd.read_csv(CONCORDANCE, sep="\t")
    acute_active, acute_up, acute_down = active_direction(frame, "acute")
    chronic_active, chronic_up, chronic_down = active_direction(
        frame,
        "chronic",
    )
    observed_any, observed_same = overlap_statistics(
        acute_active,
        acute_up,
        acute_down,
        chronic_active,
        chronic_up,
        chronic_down,
    )

    rng = np.random.default_rng(SEED)
    null_any = np.empty(PERMUTATIONS, dtype=np.int32)
    null_same = np.empty(PERMUTATIONS, dtype=np.int32)
    chronic_category = np.zeros(len(frame), dtype=np.int8)
    chronic_category[chronic_up] = 1
    chronic_category[chronic_down] = 2
    for index in range(PERMUTATIONS):
        permuted = rng.permutation(chronic_category)
        perm_active = permuted != 0
        perm_up = permuted == 1
        perm_down = permuted == 2
        null_any[index], null_same[index] = overlap_statistics(
            acute_active,
            acute_up,
            acute_down,
            perm_active,
            perm_up,
            perm_down,
        )

    acute_lfc = frame["log2FoldChange_acute"].to_numpy()
    chronic_lfc = frame["log2FoldChange_chronic"].to_numpy()
    active_either = acute_active | chronic_active
    active_both = acute_active & chronic_active
    rho_all = float(spearmanr(acute_lfc, chronic_lfc).statistic)
    rho_active_either = float(
        spearmanr(acute_lfc[active_either], chronic_lfc[active_either]).statistic
    )
    rho_active_both = float(
        spearmanr(acute_lfc[active_both], chronic_lfc[active_both]).statistic
    )

    result = {
        "n_joined_genes": int(len(frame)),
        "thresholds": {
            "fdr": FDR_CUTOFF,
            "absolute_log2_fold_change": LFC_CUTOFF,
            "base_mean": BASE_MEAN_CUTOFF,
        },
        "active_gene_counts": {
            "acute": int(acute_active.sum()),
            "chronic": int(chronic_active.sum()),
        },
        "observed_overlap": {
            "any_direction": observed_any,
            "same_direction": observed_same,
        },
        "permutation": {
            "permutations": PERMUTATIONS,
            "seed": SEED,
            "null_any_mean": float(null_any.mean()),
            "null_any_95_percentile": float(np.percentile(null_any, 95)),
            "any_enrichment_p": float(
                (1 + (null_any >= observed_any).sum()) / (PERMUTATIONS + 1)
            ),
            "null_same_mean": float(null_same.mean()),
            "null_same_95_percentile": float(np.percentile(null_same, 95)),
            "same_enrichment_p": float(
                (1 + (null_same >= observed_same).sum()) / (PERMUTATIONS + 1)
            ),
        },
        "spearman": {
            "all_genes": rho_all,
            "all_genes_bootstrap_95_ci": bootstrap_spearman_ci(
                acute_lfc,
                chronic_lfc,
                rng,
            ),
            "active_in_either": rho_active_either,
            "active_in_both": rho_active_both,
        },
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
