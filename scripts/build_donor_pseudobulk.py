from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
STRETCHED = PROCESSED / "stretched"
RESULTS = ROOT / "results"

SAMPLE_MAP = {
    "M19N": ("N1", "normal", "GSE150482"),
    "M30N": ("N2", "normal", "GSE150482"),
    "M33N": ("N3", "normal", "GSE150482"),
    "M22T": ("D1", "tendinopathy", "GSE150482"),
    "M26T": ("D2", "tendinopathy", "GSE150482"),
    "M33T": ("D3", "tendinopathy", "GSE150482"),
    "MSK1248": ("N1", "normal", "CELLxGENE_quadriceps"),
    "MSK1266": ("N2", "normal", "CELLxGENE_quadriceps"),
    "MSK792": ("N3", "normal", "CELLxGENE_quadriceps"),
    "MSK778": ("D1", "injury", "CELLxGENE_quadriceps"),
    "MSK779": ("D2", "injury", "CELLxGENE_quadriceps"),
    "MSK793": ("D3", "injury", "CELLxGENE_quadriceps"),
}


def aggregate_unique_symbols(
    counts_by_feature: sparse.csr_matrix,
    symbols: pd.Series,
) -> tuple[sparse.csr_matrix, pd.Index]:
    symbols = symbols.astype(str).reset_index(drop=True)
    unique_symbols = pd.Index(sorted(symbols.unique()), name="gene")
    code = pd.Categorical(symbols, categories=unique_symbols).codes
    group = sparse.csr_matrix(
        (
            np.ones(len(code), dtype=np.int32),
            (np.arange(len(code)), code),
        ),
        shape=(len(code), len(unique_symbols)),
    )
    aggregated = (counts_by_feature.T @ group).tocsr()
    return aggregated, unique_symbols


def aggregate_by_sample(
    counts: sparse.csr_matrix,
    sample_ids: pd.Series,
    sample_order: list[str],
) -> sparse.csr_matrix:
    code = pd.Categorical(sample_ids.astype(str), categories=sample_order).codes
    if (code < 0).any():
        raise RuntimeError("Unexpected sample ID")
    group = sparse.csr_matrix(
        (
            np.ones(len(code), dtype=np.int32),
            (np.arange(len(code)), code),
        ),
        shape=(len(code), len(sample_order)),
    )
    return (counts.T @ group).tocsr()


def qc_summary(obs: pd.DataFrame, sample_order: list[str]) -> pd.DataFrame:
    return (
        obs.groupby("sample_id", observed=True)
        .agg(
            cells=("n_genes", "size"),
            n_genes_median=("n_genes", "median"),
            n_counts_median=("n_counts", "median"),
            pct_mt_median=("pct_mt", "median"),
            hash_fraction_median=("hash_fraction", "median"),
        )
        .reindex(sample_order)
        .reset_index()
    )


def build_stretched() -> None:
    adatas = []
    sample_order = ["N1", "N2", "N3", "D1", "D2", "D3"]
    for condition in ["normal", "tendinopathy"]:
        path = STRETCHED / f"gse150482_{condition}_stretched_raw_v1.h5ad"
        adata = ad.read_h5ad(path)
        keep = (
            adata.obs["n_genes"].ge(1400)
            & adata.obs["hash_fraction"].ge(0.5)
            & adata.obs["donor_id"].notna()
        )
        adata = adata[keep].copy()
        adata.obs["sample_id"] = adata.obs["donor_id"].map(
            {key: value[0] for key, value in SAMPLE_MAP.items()}
        )
        adata.obs["group"] = adata.obs["donor_id"].map(
            {key: value[1] for key, value in SAMPLE_MAP.items()}
        )
        adatas.append(adata)

    combined = ad.concat(
        adatas,
        join="inner",
        merge="same",
        label="source_condition",
        index_unique="__",
    )
    combined.obs["cell_id"] = combined.obs_names.astype(str)
    counts = aggregate_by_sample(
        combined.X.tocsr(),
        combined.obs["sample_id"],
        sample_order,
    )
    counts_by_gene, genes = aggregate_unique_symbols(
        counts,
        combined.var["gene_symbol"],
    )

    metadata = pd.DataFrame(
        {
            "sample_id": sample_order,
            "condition": ["normal"] * 3 + ["tendinopathy"] * 3,
            "dataset": "GSE150482_stretched",
        }
    )
    metadata = metadata.merge(
        qc_summary(combined.obs, sample_order),
        on="sample_id",
        how="left",
    )
    metadata.to_csv(
        RESULTS / "stretched_donor_metadata_v1.tsv",
        sep="\t",
        index=False,
    )

    pb = ad.AnnData(
        X=counts_by_gene.tocsr(),
        obs=metadata.set_index("sample_id"),
        var=pd.DataFrame(index=genes),
    )
    pb.write_h5ad(
        PROCESSED / "gse150482_stretched_donor_pseudobulk_v1.h5ad"
    )
    pd.DataFrame(
        counts_by_gene.T.toarray(),
        index=genes,
        columns=sample_order,
    ).to_csv(
        RESULTS / "stretched_donor_pseudobulk_counts_v1.tsv",
        sep="\t",
    )


def build_acute() -> None:
    path = ROOT / "data/raw/cellxgene/quadriceps_tendon_snrna_v1.h5ad"
    adata = ad.read_h5ad(path, backed="r")
    mask = adata.obs["cell_type"].astype(str).eq("fibroblast").to_numpy()
    obs = adata.obs.loc[mask].copy()
    obs["cell_id"] = obs.index.astype(str)
    obs["n_counts"] = obs["nCount_RNA"].astype(float)
    obs["n_genes"] = obs["nFeature_RNA"].astype(float)
    obs["pct_mt"] = obs["subsets_mito_percent"].astype(float)
    obs["hash_fraction"] = np.nan
    obs["sample_id"] = obs["donor_id"].map(
        {key: value[0] for key, value in SAMPLE_MAP.items()}
    )
    obs["group"] = obs["donor_id"].map(
        {key: value[1] for key, value in SAMPLE_MAP.items()}
    )

    counts = adata.raw.X[mask].tocsr()
    sample_order = ["N1", "N2", "N3", "D1", "D2", "D3"]
    counts_by_sample = aggregate_by_sample(
        counts,
        obs["sample_id"],
        sample_order,
    )
    counts_by_gene, genes = aggregate_unique_symbols(
        counts_by_sample,
        adata.raw.var["feature_name"],
    )

    metadata = pd.DataFrame(
        {
            "sample_id": sample_order,
            "condition": ["normal"] * 3 + ["injury"] * 3,
            "dataset": "CELLxGENE_quadriceps",
        }
    )
    metadata = metadata.merge(
        qc_summary(obs, sample_order),
        on="sample_id",
        how="left",
    )
    metadata.to_csv(
        RESULTS / "acute_donor_metadata_v1.tsv",
        sep="\t",
        index=False,
    )

    pb = ad.AnnData(
        X=counts_by_gene.tocsr(),
        obs=metadata.set_index("sample_id"),
        var=pd.DataFrame(index=genes),
    )
    pb.write_h5ad(
        PROCESSED / "quadriceps_acute_donor_pseudobulk_v1.h5ad"
    )
    pd.DataFrame(
        counts_by_gene.T.toarray(),
        index=genes,
        columns=sample_order,
    ).to_csv(
        RESULTS / "acute_donor_pseudobulk_counts_v1.tsv",
        sep="\t",
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    build_stretched()
    build_acute()
    print("Stretched donor metadata:")
    print(
        pd.read_csv(
            RESULTS / "stretched_donor_metadata_v1.tsv",
            sep="\t",
        ).to_string(index=False)
    )
    print("\nAcute donor metadata:")
    print(
        pd.read_csv(
            RESULTS / "acute_donor_metadata_v1.tsv",
            sep="\t",
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
