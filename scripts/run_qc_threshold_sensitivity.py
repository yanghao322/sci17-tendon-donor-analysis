from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

from build_donor_pseudobulk import (
    SAMPLE_MAP,
    STRETCHED,
    aggregate_by_sample,
    aggregate_unique_symbols,
)
from run_donor_deseq2 import classify


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ACUTE_DE = RESULTS / "donor_deseq2_acute_v1.tsv"

SCENARIOS = [
    ("supplementary_loose", 1000, 0.40),
    ("supplementary_strict_hash", 1400, 0.60),
    ("supplementary_strict_genes", 1800, 0.50),
]
SAMPLE_ORDER = ["N1", "N2", "N3", "D1", "D2", "D3"]
KEY_GENES = ["POSTN", "SFRP2", "DCBLD2", "FBLN1", "CLU", "COMP", "THBS4"]


def build_filtered_stretched(
    min_genes: int,
    min_hash_fraction: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    adatas = []
    retained_cells: dict[str, int] = {}
    for condition in ["normal", "tendinopathy"]:
        path = STRETCHED / f"gse150482_{condition}_stretched_raw_v1.h5ad"
        adata = ad.read_h5ad(path)
        keep = (
            adata.obs["n_genes"].ge(min_genes)
            & adata.obs["hash_fraction"].ge(min_hash_fraction)
            & adata.obs["donor_id"].notna()
        )
        adata = adata[keep].copy()
        retained_cells[condition] = int(adata.n_obs)
        adata.obs["sample_id"] = adata.obs["donor_id"].map(
            {key: value[0] for key, value in SAMPLE_MAP.items()}
        )
        adatas.append(adata)

    combined = ad.concat(
        adatas,
        join="inner",
        merge="same",
        label="source_condition",
        index_unique="__",
    )
    missing = sorted(set(SAMPLE_ORDER) - set(combined.obs["sample_id"].astype(str)))
    if missing:
        raise RuntimeError(f"QC scenario lost donors: {missing}")

    sample_counts = aggregate_by_sample(
        combined.X.tocsr(),
        combined.obs["sample_id"],
        SAMPLE_ORDER,
    )
    counts_by_gene, genes = aggregate_unique_symbols(
        sample_counts,
        combined.var["gene_symbol"],
    )
    counts = pd.DataFrame(
        counts_by_gene.T.toarray(),
        index=genes,
        columns=SAMPLE_ORDER,
    )
    return counts, retained_cells


def run_chronic_deseq2(counts: pd.DataFrame) -> pd.DataFrame:
    counts = counts.T
    keep = (counts >= 10).sum(axis=0) >= 3
    counts = counts.loc[:, keep]
    metadata = pd.DataFrame(
        {
            "condition": ["normal"] * 3 + ["tendinopathy"] * 3,
        },
        index=SAMPLE_ORDER,
    )
    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design="~condition",
        refit_cooks=True,
        quiet=True,
        n_cpus=1,
    )
    dds.deseq2()
    stats = DeseqStats(
        dds,
        contrast=["condition", "tendinopathy", "normal"],
        alpha=0.05,
        independent_filter=True,
        quiet=True,
        n_cpus=1,
    )
    stats.summary()
    result = stats.results_df.copy()
    result.index.name = "gene"
    return result.reset_index()


def summarize_scenario(
    scenario: str,
    min_genes: int,
    min_hash_fraction: float,
    normal_cells: int,
    tendinopathy_cells: int,
    chronic_de: pd.DataFrame,
) -> dict[str, object]:
    acute = pd.read_csv(ACUTE_DE, sep="\t")
    joined = acute.merge(
        chronic_de,
        on="gene",
        suffixes=("_acute", "_chronic"),
        how="inner",
    )
    joined["classification"] = classify(joined, 1.0, 0.05)
    counts = joined["classification"].value_counts().to_dict()
    key = joined.set_index("gene").reindex(KEY_GENES)
    key_text = ";".join(
        f"{gene}={key.loc[gene, 'classification']}"
        if gene in key.index and pd.notna(key.loc[gene, "classification"])
        else f"{gene}=not_tested"
        for gene in KEY_GENES
    )
    return {
        "scenario": scenario,
        "n_genes_min": min_genes,
        "hash_fraction_min": min_hash_fraction,
        "normal_cells": normal_cells,
        "tendinopathy_cells": tendinopathy_cells,
        "tested_genes": len(chronic_de),
        "fdr_significant": int(chronic_de["padj"].lt(0.05).sum()),
        "shared_up": int(counts.get("shared_up", 0)),
        "shared_down": int(counts.get("shared_down", 0)),
        "acute_only_up": int(counts.get("acute_only_up", 0)),
        "acute_only_down": int(counts.get("acute_only_down", 0)),
        "tendinopathy_only_up": int(counts.get("chronic_only_up", 0)),
        "tendinopathy_only_down": int(counts.get("chronic_only_down", 0)),
        "direction_opposite": int(counts.get("opposite_direction", 0)),
        "key_gene_classes": key_text,
    }


def main() -> None:
    existing_chronic = pd.read_csv(
        RESULTS / "donor_deseq2_chronic_v1.tsv",
        sep="\t",
    )
    metadata = pd.read_csv(
        RESULTS / "stretched_donor_metadata_v1.tsv",
        sep="\t",
    )
    rows = [
        summarize_scenario(
            "primary",
            1400,
            0.50,
            int(metadata.loc[metadata["condition"].eq("normal"), "cells"].sum()),
            int(
                metadata.loc[
                    metadata["condition"].eq("tendinopathy"), "cells"
                ].sum()
            ),
            existing_chronic,
        )
    ]

    for scenario, min_genes, min_hash_fraction in SCENARIOS:
        counts, retained = build_filtered_stretched(
            min_genes,
            min_hash_fraction,
        )
        chronic_de = run_chronic_deseq2(counts)
        rows.append(
            summarize_scenario(
                scenario,
                min_genes,
                min_hash_fraction,
                retained["normal"],
                retained["tendinopathy"],
                chronic_de,
            )
        )

    output = pd.DataFrame(rows)
    output.to_csv(
        RESULTS / "donor_qc_threshold_sensitivity_v1.tsv",
        sep="\t",
        index=False,
    )
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
