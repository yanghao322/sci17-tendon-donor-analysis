from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy.stats import mannwhitneyu


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

DATASETS = {
    "acute": {
        "path": PROCESSED / "quadriceps_acute_donor_pseudobulk_v1.h5ad",
        "case": "injury",
        "control": "normal",
        "label": "Acute injury vs normal",
    },
    "chronic": {
        "path": PROCESSED / "gse150482_stretched_donor_pseudobulk_v1.h5ad",
        "case": "tendinopathy",
        "control": "normal",
        "label": "Chronic tendinopathy vs normal",
    },
}

MODULES = {
    "homeostatic": ["PI16", "FBLN1", "COL14A1", "CEBPD"],
    "repair_activated": ["COL3A1", "ADAM12", "COMP", "TGFBI", "CTHRC1"],
    "chondrogenic": ["SOX9", "ACAN", "COL2A1", "COMP"],
    "immune_matrix": ["IL6", "CCL2", "CXCL8", "MMP1", "MMP3"],
    "senescence_stress": ["CDKN1A", "CDKN2A"],
}

KEY_GENES = [
    "POSTN",
    "SERPINE1",
    "CTHRC1",
    "TPM1",
    "GALNT1",
    "DCBLD2",
    "COL3A1",
    "COL1A1",
    "COL5A2",
    "TGFBI",
    "SFRP2",
    "IL6",
    "CXCL1",
    "CCL2",
    "SULF1",
    "THBS1",
    "SRGN",
    "SCUBE3",
    "DCN",
    "PRG4",
    "THBS4",
    "COL6A1",
    "COL6A3",
    "THBS2",
    "HTRA1",
    "CDH11",
    "IL1R1",
    "GJA1",
]


def run_deseq2(name: str, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    adata = ad.read_h5ad(config["path"])
    counts = pd.DataFrame(
        adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X),
        index=adata.obs_names.astype(str),
        columns=adata.var_names.astype(str),
    )
    keep = (counts >= 10).sum(axis=0) >= 3
    counts = counts.loc[:, keep]

    metadata = adata.obs[["condition"]].copy()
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
        contrast=["condition", config["case"], config["control"]],
        alpha=0.05,
        independent_filter=True,
        quiet=True,
        n_cpus=1,
    )
    stats.summary()
    result = stats.results_df.copy()
    result.index.name = "gene"
    result = result.reset_index()
    result["log2FoldChange_ci95_low"] = (
        result["log2FoldChange"] - 1.96 * result["lfcSE"]
    )
    result["log2FoldChange_ci95_high"] = (
        result["log2FoldChange"] + 1.96 * result["lfcSE"]
    )
    result.insert(0, "dataset", name)
    result.insert(1, "contrast", config["label"])
    result.to_csv(
        RESULTS / f"donor_deseq2_{name}_v1.tsv",
        sep="\t",
        index=False,
    )

    normalised = counts.div(counts.sum(axis=1), axis=0) * 1e6
    normalised = np.log1p(normalised)
    normalised.insert(0, "condition", metadata["condition"].to_numpy())
    normalised.to_csv(
        RESULTS / f"donor_log_cpm_{name}_v1.tsv",
        sep="\t",
    )
    return result, normalised


def classify(
    joined: pd.DataFrame,
    lfc_cutoff: float,
    fdr_cutoff: float,
    base_mean_cutoff: float = 20,
) -> pd.Series:
    acute_active = (
        joined["padj_acute"].lt(fdr_cutoff)
        & joined["baseMean_acute"].ge(base_mean_cutoff)
        & joined["log2FoldChange_acute"].abs().ge(lfc_cutoff)
    )
    chronic_active = (
        joined["padj_chronic"].lt(fdr_cutoff)
        & joined["baseMean_chronic"].ge(base_mean_cutoff)
        & joined["log2FoldChange_chronic"].abs().ge(lfc_cutoff)
    )
    acute_up = joined["log2FoldChange_acute"].gt(0)
    chronic_up = joined["log2FoldChange_chronic"].gt(0)

    labels = pd.Series("not_classified", index=joined.index, dtype=object)
    labels.loc[acute_active & ~chronic_active & acute_up] = "acute_only_up"
    labels.loc[acute_active & ~chronic_active & ~acute_up] = "acute_only_down"
    labels.loc[chronic_active & ~acute_active & chronic_up] = "chronic_only_up"
    labels.loc[chronic_active & ~acute_active & ~chronic_up] = "chronic_only_down"
    labels.loc[
        acute_active & chronic_active & acute_up & chronic_up
    ] = "shared_up"
    labels.loc[
        acute_active & chronic_active & ~acute_up & ~chronic_up
    ] = "shared_down"
    labels.loc[
        acute_active & chronic_active & (acute_up != chronic_up)
    ] = "opposite_direction"
    return labels


def module_scores(dataset: str, frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.drop(columns="condition")
    z = (values - values.mean(axis=0)) / values.std(axis=0).replace(0, np.nan)
    rows = []
    for module, genes in MODULES.items():
        used = [gene for gene in genes if gene in z.columns]
        if not used:
            continue
        score = z[used].mean(axis=1)
        for sample_id, value in score.items():
            rows.append(
                {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "condition": frame.loc[sample_id, "condition"],
                    "module": module,
                    "score": float(value),
                    "genes_used": ",".join(used),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = {}
    normalised = {}
    for name, config in DATASETS.items():
        results[name], normalised[name] = run_deseq2(name, config)

    joined = results["acute"].merge(
        results["chronic"],
        on="gene",
        suffixes=("_acute", "_chronic"),
        how="inner",
    )

    summaries = {}
    sensitivity_rows = []
    for lfc_cutoff, fdr_cutoff in [
        (0.5, 0.05),
        (1.0, 0.05),
        (0.5, 0.10),
        (1.0, 0.10),
    ]:
        key = f"lfc_{lfc_cutoff}_fdr_{fdr_cutoff}"
        joined[key] = classify(joined, lfc_cutoff, fdr_cutoff)
        summaries[key] = joined[key].value_counts().to_dict()
        sensitivity_rows.extend(
            {
                "analysis": key,
                "classification": label,
                "genes": count,
            }
            for label, count in summaries[key].items()
        )

    main_key = "lfc_1.0_fdr_0.05"
    joined["classification"] = joined[main_key]
    joined.to_csv(
        RESULTS / "donor_acute_chronic_concordance_v1.tsv",
        sep="\t",
        index=False,
    )

    key_table = joined.set_index("gene").reindex(KEY_GENES)
    key_table.to_csv(
        RESULTS / "donor_key_genes_v1.tsv",
        sep="\t",
    )

    no_mito = joined[~joined["gene"].str.startswith("MT-")].copy()
    no_mito["classification"] = classify(no_mito, 1.0, 0.05)
    summaries["exclude_mt_lfc_1.0_fdr_0.05"] = (
        no_mito["classification"].value_counts().to_dict()
    )
    sensitivity_rows.extend(
        {
            "analysis": "exclude_mt_lfc_1.0_fdr_0.05",
            "classification": label,
            "genes": count,
        }
        for label, count in summaries[
            "exclude_mt_lfc_1.0_fdr_0.05"
        ].items()
    )
    pd.DataFrame(sensitivity_rows).to_csv(
        RESULTS / "donor_classification_threshold_sensitivity_v1.tsv",
        sep="\t",
        index=False,
    )

    modules = pd.concat(
        [
            module_scores("acute", normalised["acute"]),
            module_scores("chronic", normalised["chronic"]),
        ],
        ignore_index=True,
    )
    module_rows = []
    for (dataset, module), frame in modules.groupby(["dataset", "module"]):
        case = frame[~frame["condition"].eq("normal")]["score"].to_numpy()
        control = frame[frame["condition"].eq("normal")]["score"].to_numpy()
        u = mannwhitneyu(case, control, alternative="two-sided")
        module_rows.append(
            {
                "dataset": dataset,
                "module": module,
                "n_case": len(case),
                "n_control": len(control),
                "median_case": float(np.median(case)),
                "median_control": float(np.median(control)),
                "median_difference": float(np.median(case) - np.median(control)),
                "cliffs_delta": float(
                    2 * u.statistic / (len(case) * len(control)) - 1
                ),
                "mannwhitney_p": float(u.pvalue),
            }
        )
    module_summary = pd.DataFrame(module_rows)
    modules.to_csv(
        RESULTS / "donor_module_scores_v1.tsv",
        sep="\t",
        index=False,
    )
    module_summary.to_csv(
        RESULTS / "donor_module_comparisons_v1.tsv",
        sep="\t",
        index=False,
    )

    summary = {
        "design": {
            "acute_samples": "3 normal, 3 injury; donor-level pseudobulk",
            "chronic_samples": "3 normal, 3 stretched tendinopathy; donor-level pseudobulk",
            "model": "PyDESeq2 negative-binomial, ~condition",
            "main_classification_threshold": {
                "fdr": 0.05,
                "absolute_log2fold_change": 1.0,
                "base_mean": 20,
            },
        },
        "tested_genes": {
            "acute": int(len(results["acute"])),
            "chronic": int(len(results["chronic"])),
            "joined": int(len(joined)),
        },
        "significant_genes": {
            "acute_fdr_0_05": int(results["acute"]["padj"].lt(0.05).sum()),
            "chronic_fdr_0_05": int(results["chronic"]["padj"].lt(0.05).sum()),
        },
        "classification_counts": summaries,
        "module_comparisons": module_summary.to_dict(orient="records"),
    }
    (RESULTS / "donor_analysis_summary_v1.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("Tested genes:", summary["tested_genes"])
    print("Significant genes:", summary["significant_genes"])
    for key, value in summaries.items():
        print(key, value)
    print("\nModules:")
    print(module_summary.to_string(index=False))
    print("\nKey genes:")
    print(
        key_table[
            [
                "log2FoldChange_acute",
                "padj_acute",
                "log2FoldChange_chronic",
                "padj_chronic",
                "classification",
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()
