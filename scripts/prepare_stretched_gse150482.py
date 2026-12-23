from __future__ import annotations

import gzip
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/tendon_gse150482"
STRETCHED = RAW / "stretched"
OUT = ROOT / "data/processed/stretched"

CONDITIONS = {
    "normal": {
        "matrix": STRETCHED / "normal_matrix.mtx.gz",
        "barcodes": STRETCHED / "normal_barcodes.tsv.gz",
        "hashes": RAW / "normal_hashes.csv.gz",
    },
    "tendinopathy": {
        "matrix": STRETCHED / "disease_matrix.mtx.gz",
        "barcodes": STRETCHED / "disease_barcodes.tsv.gz",
        "hashes": RAW / "disease_hashes.csv.gz",
    },
}
FEATURES = RAW / "features.tsv.gz"


def load_features() -> pd.DataFrame:
    features = pd.read_csv(
        FEATURES,
        sep="\t",
        header=None,
        names=["feature_id", "gene_symbol", "feature_type"],
        dtype=str,
    )
    if features["feature_id"].duplicated().any():
        raise RuntimeError("Feature IDs are not unique")
    return features


def load_barcodes(path: Path) -> pd.Index:
    barcodes = pd.read_csv(path, sep="\t", header=None, dtype=str)[0]
    if barcodes.duplicated().any():
        raise RuntimeError(f"Duplicate barcodes in {path}")
    return pd.Index(barcodes, name="cell_id")


def load_hash_assignment(path: Path, barcodes: pd.Index) -> pd.DataFrame:
    hashes = pd.read_csv(path, index_col=0)
    hashes.index = hashes.index.astype(str).str.strip()
    hashes.columns = hashes.columns.astype(str).str.strip()
    joined = hashes.reindex(
        columns=barcodes.str.replace(r"-1$", "", regex=True)
    ).fillna(0)

    total = joined.sum(axis=0)
    max_count = joined.max(axis=0)
    fraction = max_count / total.replace(0, np.nan)
    donor = joined.idxmax(axis=0)
    donor[total.eq(0) | fraction.isna()] = pd.NA

    result = pd.DataFrame(
        {
            "hash_total": total.to_numpy(),
            "hash_max": max_count.to_numpy(),
            "hash_fraction": fraction.to_numpy(),
            "donor_id": donor.to_numpy(),
        },
        index=barcodes,
    )
    result["hash_pass_0_5"] = result["hash_fraction"].ge(0.5)
    return result


def read_counts(path: Path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as handle:
        matrix = mmread(handle)
    if not sparse.issparse(matrix):
        matrix = sparse.csr_matrix(matrix)
    return matrix.transpose().tocsr()


def build_condition(name: str, features: pd.DataFrame) -> ad.AnnData:
    files = CONDITIONS[name]
    barcodes = load_barcodes(files["barcodes"])
    x = read_counts(files["matrix"])
    if x.shape != (len(barcodes), len(features)):
        raise RuntimeError(
            f"{name}: matrix shape {x.shape} does not match "
            f"{len(barcodes)} barcodes x {len(features)} features"
        )

    mito = features["gene_symbol"].str.startswith("MT-").to_numpy()
    n_counts = np.asarray(x.sum(axis=1)).ravel()
    n_genes = x.getnnz(axis=1)
    mito_counts = np.asarray(x[:, mito].sum(axis=1)).ravel()
    pct_mt = np.divide(
        mito_counts,
        n_counts,
        out=np.zeros(len(n_counts), dtype=float),
        where=n_counts > 0,
    ) * 100

    obs = load_hash_assignment(files["hashes"], barcodes)
    obs["condition"] = name
    obs["n_counts"] = n_counts
    obs["n_genes"] = n_genes
    obs["pct_mt"] = pct_mt

    var = features.set_index("feature_id")
    var.index.name = None
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.var_names = features["feature_id"].to_numpy()
    adata.uns["source"] = {
        "dataset": "GSE150482 stretched",
        "condition": name,
        "matrix": str(files["matrix"].relative_to(ROOT)),
        "barcodes": str(files["barcodes"].relative_to(ROOT)),
        "hashes": str(files["hashes"].relative_to(ROOT)),
    }
    return adata


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    features = load_features()
    summary = []
    for name in CONDITIONS:
        adata = build_condition(name, features)
        adata.write_h5ad(OUT / f"gse150482_{name}_stretched_raw_v1.h5ad")

        qc = adata.obs["n_genes"].ge(1400)
        hashed = adata.obs["hash_pass_0_5"]
        for label, mask in [
            ("all_barcodes", pd.Series(True, index=adata.obs_names)),
            ("genes_ge_1400", qc),
            ("genes_ge_1400_hashed", qc & hashed),
            ("genes_ge_1400_hash_ge_0_6", qc & adata.obs["hash_fraction"].ge(0.6)),
            ("genes_ge_1400_hash_ge_0_7", qc & adata.obs["hash_fraction"].ge(0.7)),
        ]:
            selected = adata.obs.loc[mask]
            summary.append(
                {
                    "condition": name,
                    "filter": label,
                    "cells": len(selected),
                    "donors": selected["donor_id"].nunique(dropna=True),
                    "donor_counts": ";".join(
                        f"{donor}={count}"
                        for donor, count in selected["donor_id"]
                        .value_counts(dropna=True)
                        .sort_index()
                        .items()
                    ),
                }
            )
        del adata

    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(OUT / "stretched_qc_summary_v1.tsv", sep="\t", index=False)
    print(summary_frame.to_string(index=False))


if __name__ == "__main__":
    main()
