from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

GENES_TO_LABEL = {
    "POSTN",
    "SERPINE1",
    "CTHRC1",
    "COL1A1",
    "COL3A1",
    "COL5A2",
    "TGFBI",
    "ADAM12",
    "THBS1",
    "SULF1",
    "FBLN1",
    "CLU",
    "COMP",
    "THBS4",
    "DCBLD2",
    "SFRP2",
    "TPM1",
    "CACNA1C",
}

LABEL_OFFSETS = {
    "POSTN": (-30, 3),
    "CLU": (-24, 5),
    "FBLN1": (-30, 2),
    "COMP": (-22, -8),
    "THBS4": (-18, -14),
    "COL1A1": (4, 7),
    "COL3A1": (4, -9),
    "ADAM12": (4, -3),
    "TGFBI": (4, 4),
    "COL5A2": (4, 4),
    "CTHRC1": (4, -8),
    "SERPINE1": (4, -9),
    "SFRP2": (-18, 7),
    "DCBLD2": (-25, -8),
    "THBS1": (4, 4),
    "SULF1": (4, -7),
}

HEATMAP_GENES = [
    "POSTN",
    "SFRP2",
    "DCBLD2",
    "IGFBP3",
    "FAP",
    "EDIL3",
    "OLFML2B",
    "COL1A1",
    "COL3A1",
    "COL5A2",
    "TGFBI",
    "ADAM12",
    "CTHRC1",
    "SERPINE1",
    "THBS1",
    "SULF1",
    "COL4A1",
    "TAGLN",
    "FBLN1",
    "CLU",
    "COMP",
    "THBS4",
    "CD9",
    "TNXB",
]

CLASS_LABELS = {
    "shared_up": "concordant up",
    "shared_down": "concordant down",
    "acute_only_up": "acute-enriched up",
    "acute_only_down": "acute-enriched down",
    "chronic_only_up": "tendinopathy-enriched up",
    "chronic_only_down": "tendinopathy-enriched down",
    "opposite_direction": "direction-opposite",
    "not_classified": "not classified",
}


def volcano(
    ax: plt.Axes,
    frame: pd.DataFrame,
    title: str,
    lfc_cutoff: float = 1.0,
    fdr_cutoff: float = 0.05,
    base_mean_cutoff: float = 20,
) -> None:
    x = frame["log2FoldChange"]
    y = -np.log10(frame["padj"].clip(lower=1e-300))
    sig = (
        frame["padj"].lt(fdr_cutoff)
        & frame["baseMean"].ge(base_mean_cutoff)
        & x.abs().ge(lfc_cutoff)
    )
    colors = np.where(sig & x.gt(0), "#C63C4B", np.where(sig, "#286B9B", "#C7CDD4"))
    ax.scatter(x, y, s=10, c=colors, alpha=0.65, linewidths=0)
    ax.axhline(-np.log10(fdr_cutoff), color="#666666", lw=0.8, ls="--")
    ax.axvline(-lfc_cutoff, color="#666666", lw=0.8, ls=":")
    ax.axvline(lfc_cutoff, color="#666666", lw=0.8, ls=":")
    ax.set_xlim(-8, 12)
    ax.set_ylim(0, min(35, float(y.max()) + 2))
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("−log10 FDR")
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")

    selected = frame[sig].sort_values("padj")
    selected = selected[selected["gene"].isin(GENES_TO_LABEL)].head(16)
    for _, row in selected.iterrows():
        ax.annotate(
            row["gene"],
            (row["log2FoldChange"], -np.log10(max(row["padj"], 1e-300))),
            xytext=LABEL_OFFSETS.get(row["gene"], (4, 3)),
            textcoords="offset points",
            fontsize=6,
            color="#222222",
        )


def scatter_concordance(ax: plt.Axes, frame: pd.DataFrame) -> None:
    palette = {
        "shared_up": "#C63C4B",
        "shared_down": "#286B9B",
        "acute_only_up": "#E4A04A",
        "acute_only_down": "#7A8CC8",
        "chronic_only_up": "#7A9E45",
        "chronic_only_down": "#64A7A1",
        "opposite_direction": "#8E5AA9",
        "not_classified": "#D0D4D9",
    }
    for label, group in frame.groupby("classification"):
        ax.scatter(
            group["log2FoldChange_acute"],
            group["log2FoldChange_chronic"],
            s=11 if label == "not_classified" else 16,
            alpha=0.35 if label == "not_classified" else 0.75,
            color=palette[label],
            label=CLASS_LABELS[label],
            linewidths=0,
        )
    ax.axhline(0, color="#444444", lw=0.8)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_xlim(-8, 11)
    ax.set_ylim(-6, 8)
    ax.set_xlabel("Acute injury log2 fold change")
    ax.set_ylabel("Chronic tendinopathy log2 fold change")
    rho = spearmanr(
        frame["log2FoldChange_acute"],
        frame["log2FoldChange_chronic"],
    ).statistic
    ax.set_title(
        f"Acute–chronic gene-response concordance\nSpearman ρ = {rho:.3f}",
        loc="left",
        fontsize=9,
        fontweight="bold",
    )
    ax.legend(
        frameon=True,
        fontsize=5.5,
        loc="upper left",
        ncol=2,
        borderaxespad=0.2,
        handletextpad=0.3,
        columnspacing=0.7,
    )

    selected = frame[
        frame["gene"].isin(GENES_TO_LABEL)
        & ~frame["classification"].eq("not_classified")
    ]
    for _, row in selected.iterrows():
        ax.annotate(
            row["gene"],
            (row["log2FoldChange_acute"], row["log2FoldChange_chronic"]),
            xytext=LABEL_OFFSETS.get(row["gene"], (3, 3)),
            textcoords="offset points",
            fontsize=5.8,
            annotation_clip=True,
            clip_on=True,
        )


def class_count_panel(ax: plt.Axes, frame: pd.DataFrame) -> None:
    order = [
        "shared_up",
        "shared_down",
        "acute_only_up",
        "acute_only_down",
        "chronic_only_up",
        "chronic_only_down",
        "opposite_direction",
    ]
    counts = frame["classification"].value_counts().reindex(order, fill_value=0)
    colors = [
        "#C63C4B",
        "#286B9B",
        "#E4A04A",
        "#7A8CC8",
        "#7A9E45",
        "#64A7A1",
        "#8E5AA9",
    ]
    y = np.arange(len(order))
    ax.barh(y, counts.to_numpy(), color=colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([CLASS_LABELS[name] for name in order], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Genes")
    ax.set_title("Cross-context class sizes", loc="left", fontsize=9, fontweight="bold")
    for yi, count in zip(y, counts.to_numpy()):
        ax.text(count + 4, yi, str(int(count)), va="center", fontsize=6)


def module_panel(ax: plt.Axes, dataset: str, title: str) -> None:
    frame = pd.read_csv(RESULTS / "donor_module_scores_v1.tsv", sep="\t")
    frame = frame[frame["dataset"].eq(dataset)]
    order = [
        "homeostatic",
        "repair_activated",
        "chondrogenic",
        "immune_matrix",
        "senescence_stress",
    ]
    labels = ["Homeostatic", "Repair", "Chondrogenic", "Immune–matrix", "Stress"]
    rng = np.random.default_rng(17)
    for i, module in enumerate(order):
        part = frame[frame["module"].eq(module)]
        normal = part[part["condition"].eq("normal")]
        case = part[~part["condition"].eq("normal")]
        for values, color in [(normal, "#7B8FB0"), (case, "#C65F47")]:
            jitter = rng.uniform(-0.08, 0.08, len(values))
            ax.scatter(
                i + jitter,
                values["score"],
                s=24,
                color=color,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.plot(
            [i - 0.18, i + 0.18],
            [normal["score"].median(), case["score"].median()],
            color="#222222",
            lw=2,
        )
    ax.axhline(0, color="#777777", lw=0.7, ls="--")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Donor module score")
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    ax.text(
        0.98,
        0.03,
        "blue: normal; red: disease/injury",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color="#555555",
    )


def heatmap_panel(ax: plt.Axes, genes: list[str]) -> None:
    panels = []
    for dataset in ["acute", "chronic"]:
        frame = pd.read_csv(
            RESULTS / f"donor_log_cpm_{dataset}_v1.tsv",
            sep="\t",
            index_col=0,
        )
        condition = frame.pop("condition")
        matrix = frame.reindex(columns=genes).T
        z = matrix.sub(matrix.mean(axis=1), axis=0).div(
            matrix.std(axis=1).replace(0, np.nan),
            axis=0,
        )
        z.columns = [f"{dataset}_{column}" for column in z.columns]
        panels.append(z)
    z = pd.concat(panels, axis=1)
    sns.heatmap(
        z,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-2,
        vmax=2,
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"shrink": 0.5, "label": "row z-score"},
        yticklabels=True,
        xticklabels=True,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=65, ha="right", fontsize=6)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=6.2)
    ax.set_ylabel("")
    ax.set_title(
        "Key direction-concordant and context-enriched genes",
        loc="left",
        fontsize=9,
        fontweight="bold",
    )


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)

    acute = pd.read_csv(RESULTS / "donor_deseq2_acute_v1.tsv", sep="\t")
    chronic = pd.read_csv(RESULTS / "donor_deseq2_chronic_v1.tsv", sep="\t")
    concordance = pd.read_csv(
        RESULTS / "donor_acute_chronic_concordance_v1.tsv",
        sep="\t",
    )

    fig = plt.figure(figsize=(7.1, 5.8))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 1],
        height_ratios=[1, 1],
        wspace=0.38,
        hspace=0.52,
    )
    volcano(
        fig.add_subplot(gs[0, 0]),
        acute,
        "A  Acute rupture (donor level)",
    )
    volcano(
        fig.add_subplot(gs[0, 1]),
        chronic,
        "B  Stretched tendinopathy TPCs",
    )
    scatter_concordance(
        fig.add_subplot(gs[1, 0]),
        concordance,
    )
    class_count_panel(fig.add_subplot(gs[1, 1]), concordance)
    fig.text(
        0.01,
        0.01,
        "FDR < 0.05; |log2FC| ≥ 1; base mean ≥ 20. Acute: 3 normal vs 3 injury donors. Chronic: 3 normal vs 3 tendinopathy donors.",
        fontsize=5.7,
        color="#555555",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.10)
    for suffix in ["png", "svg"]:
        fig.savefig(
            FIGURES / f"Figure1_donor_differential_expression.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)

    fig = plt.figure(figsize=(7.1, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.22], hspace=0.48, wspace=0.34)
    module_panel(
        fig.add_subplot(gs[0, 0]),
        "acute",
        "A  Acute rupture module scores",
    )
    module_panel(
        fig.add_subplot(gs[0, 1]),
        "chronic",
        "B  Chronic tendinopathy module scores",
    )
    heatmap_panel(
        fig.add_subplot(gs[1, :]),
        HEATMAP_GENES,
    )
    fig.text(
        0.02,
        0.01,
        "Module scores are means of gene-wise z-scores across the six donor pseudobulk samples in each dataset. Heatmap columns are individual donors.",
        fontsize=5.7,
        color="#555555",
    )
    fig.subplots_adjust(left=0.10, right=0.96, top=0.94, bottom=0.10)
    for suffix in ["png", "svg"]:
        fig.savefig(
            FIGURES / f"Figure2_donor_state_programs.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    print("Wrote Figure1 and Figure2 (PNG + SVG)")


if __name__ == "__main__":
    main()
