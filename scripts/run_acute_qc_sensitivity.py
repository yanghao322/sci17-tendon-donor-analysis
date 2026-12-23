from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

from build_donor_pseudobulk import (
    SAMPLE_MAP,
    aggregate_by_sample,
    aggregate_unique_symbols,
)
from run_donor_deseq2 import classify


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ACUTE_RAW = ROOT / "data/raw/cellxgene/quadriceps_tendon_snrna_v1.h5ad"
CHRONIC_DE = RESULTS / "donor_deseq2_chronic_v1.tsv"
SAMPLE_ORDER = ["N1", "N2", "N3", "D1", "D2", "D3"]
KEY_GENES = ["POSTN", "SFRP2", "DCBLD2", "FBLN1", "CLU", "COMP", "THBS4"]
SCENARIOS = [
    ("primary", 0),
    ("supplementary_genes_ge_500", 500),
    ("supplementary_genes_ge_800", 800),
]


def build_acute_pseudobulk(min_genes: int) -> tuple[pd.DataFrame, dict[str, int]]:
    adata = ad.read_h5ad(ACUTE_RAW, backed="r")
    fibroblast_mask = adata.obs["cell_type"].astype(str).eq("fibroblast")
    if min_genes > 0:
        fibroblast_mask &= adata.obs["nFeature_RNA"].ge(min_genes)
    mask = fibroblast_mask.to_numpy()
    obs = adata.obs.loc[mask].copy()
    obs["sample_id"] = obs["donor_id"].map(
        {key: value[0] for key, value in SAMPLE_MAP.items()}
    )
    counts = adata.raw.X[mask].tocsr()
    counts_by_sample = aggregate_by_sample(
        counts,
        obs["sample_id"],
        SAMPLE_ORDER,
    )
    counts_by_gene, genes = aggregate_unique_symbols(
        counts_by_sample,
        adata.raw.var["feature_name"],
    )
    retained = {
        sample: int(obs["sample_id"].eq(sample).sum())
        for sample in SAMPLE_ORDER
    }
    matrix = pd.DataFrame(
        counts_by_gene.T.toarray(),
        index=genes,
        columns=SAMPLE_ORDER,
    )
    return matrix, retained


def run_acute_deseq2(counts: pd.DataFrame) -> pd.DataFrame:
    counts = counts.T
    keep = (counts >= 10).sum(axis=0) >= 3
    counts = counts.loc[:, keep]
    metadata = pd.DataFrame(
        {"condition": ["normal"] * 3 + ["injury"] * 3},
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
        contrast=["condition", "injury", "normal"],
        alpha=0.05,
        independent_filter=True,
        quiet=True,
        n_cpus=1,
    )
    stats.summary()
    result = stats.results_df.copy()
    result.index.name = "gene"
    return result.reset_index()


def summarize(
    scenario: str,
    min_genes: int,
    retained: dict[str, int],
    acute_de: pd.DataFrame,
) -> dict[str, object]:
    chronic = pd.read_csv(CHRONIC_DE, sep="\t")
    joined = acute_de.merge(
        chronic,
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
        "n1_cells": retained["N1"],
        "n2_cells": retained["N2"],
        "n3_cells": retained["N3"],
        "d1_cells": retained["D1"],
        "d2_cells": retained["D2"],
        "d3_cells": retained["D3"],
        "tested_genes": len(acute_de),
        "fdr_significant": int(acute_de["padj"].lt(0.05).sum()),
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
    rows = []
    for scenario, min_genes in SCENARIOS:
        matrix, retained = build_acute_pseudobulk(min_genes)
        acute_de = run_acute_deseq2(matrix)
        rows.append(summarize(scenario, min_genes, retained, acute_de))
    output = pd.DataFrame(rows)
    output.to_csv(
        RESULTS / "acute_qc_threshold_sensitivity_v1.tsv",
        sep="\t",
        index=False,
    )
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
