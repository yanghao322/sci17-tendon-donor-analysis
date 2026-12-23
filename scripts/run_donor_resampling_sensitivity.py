from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

from run_donor_deseq2 import classify


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ACUTE = ROOT / "data/processed/quadriceps_acute_donor_pseudobulk_v1.h5ad"
CHRONIC = ROOT / "data/processed/gse150482_stretched_donor_pseudobulk_v1.h5ad"
KEY_GENES = ["POSTN", "SFRP2", "DCBLD2", "FBLN1", "CLU", "COMP", "THBS4"]
DROP_PAIRS = [("N1", "D1"), ("N2", "D2"), ("N3", "D3")]


def counts_frame(path: Path, dropped: set[str]) -> tuple[pd.DataFrame, pd.Series]:
    adata = ad.read_h5ad(path)
    keep = ~adata.obs_names.astype(str).isin(dropped)
    adata = adata[keep].copy()
    counts = pd.DataFrame(
        adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X),
        index=adata.obs_names.astype(str),
        columns=adata.var_names.astype(str),
    )
    metadata = adata.obs["condition"].copy()
    return counts, metadata


def run_deseq2(
    counts: pd.DataFrame,
    metadata: pd.Series,
    case: str,
    control: str,
) -> pd.DataFrame:
    keep = (counts >= 10).sum(axis=0) >= 3
    counts = counts.loc[:, keep]
    dds = DeseqDataSet(
        counts=counts,
        metadata=pd.DataFrame({"condition": metadata}),
        design="~condition",
        refit_cooks=True,
        quiet=True,
        n_cpus=1,
    )
    dds.deseq2()
    stats = DeseqStats(
        dds,
        contrast=["condition", case, control],
        alpha=0.05,
        independent_filter=True,
        quiet=True,
        n_cpus=1,
    )
    stats.summary()
    result = stats.results_df.copy()
    result.index.name = "gene"
    return result.reset_index()


def main() -> None:
    rows = []
    for normal, disease in DROP_PAIRS:
        dropped = {normal, disease}
        acute_counts, acute_meta = counts_frame(ACUTE, dropped)
        chronic_counts, chronic_meta = counts_frame(CHRONIC, dropped)

        acute_de = run_deseq2(
            acute_counts,
            acute_meta,
            case="injury",
            control="normal",
        )
        chronic_de = run_deseq2(
            chronic_counts,
            chronic_meta,
            case="tendinopathy",
            control="normal",
        )
        joined = acute_de.merge(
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
        rows.append(
            {
                "scenario": f"drop_{normal}_{disease}",
                "dropped_normal": normal,
                "dropped_disease": disease,
                "acute_tested_genes": len(acute_de),
                "chronic_tested_genes": len(chronic_de),
                "joined_genes": len(joined),
                "acute_fdr_significant": int(acute_de["padj"].lt(0.05).sum()),
                "chronic_fdr_significant": int(chronic_de["padj"].lt(0.05).sum()),
                "shared_up": int(counts.get("shared_up", 0)),
                "shared_down": int(counts.get("shared_down", 0)),
                "acute_only_up": int(counts.get("acute_only_up", 0)),
                "acute_only_down": int(counts.get("acute_only_down", 0)),
                "tendinopathy_only_up": int(counts.get("chronic_only_up", 0)),
                "tendinopathy_only_down": int(counts.get("chronic_only_down", 0)),
                "direction_opposite": int(counts.get("opposite_direction", 0)),
                "key_gene_classes": key_text,
            }
        )

    output = pd.DataFrame(rows)
    output.to_csv(
        RESULTS / "donor_leave_one_pair_sensitivity_v1.tsv",
        sep="\t",
        index=False,
    )
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
