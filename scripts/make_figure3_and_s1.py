from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SHARED_GENES = ["POSTN", "SFRP2", "DCBLD2", "FBLN1", "CLU", "COMP", "THBS4"]
OPPOSITE_GENES = ["CACNA1C", "OGN", "VMP1", "RSPO2", "BCL2"]
SCENARIO_LABELS = {
    "primary": "Primary\n1400/0.5",
    "supplementary_loose": "Loose\n1000/0.4",
    "supplementary_strict_hash": "Strict hash\n1400/0.6",
    "supplementary_strict_genes": "Strict genes\n1800/0.5",
}
SCENARIO_ORDER = list(SCENARIO_LABELS)
ACUTE_COLOR = "#0072B2"
CHRONIC_COLOR = "#D55E00"


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.7, length=3)


def forest_panel(ax: plt.Axes, rows: pd.DataFrame, genes: list[str], title: str) -> None:
    y = np.arange(len(genes))
    rows = rows.loc[genes]
    for offset, suffix, color, marker, label in [
        (-0.14, "_acute", ACUTE_COLOR, "o", "Acute rupture"),
        (0.14, "_chronic", CHRONIC_COLOR, "s", "Tendinopathy TPCs"),
    ]:
        x = rows[f"log2FoldChange{suffix}"].to_numpy()
        low = rows[f"log2FoldChange_ci95_low{suffix}"].to_numpy()
        high = rows[f"log2FoldChange_ci95_high{suffix}"].to_numpy()
        ax.errorbar(
            x,
            y + offset,
            xerr=np.vstack([x - low, high - x]),
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=2.2,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=label,
            zorder=3,
        )
    ax.axvline(0, color="#666666", lw=0.8, ls="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(genes, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("log2 fold change (95% Wald CI)")
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=6)
    ax.grid(axis="x", color="#E3E7EB", lw=0.55, zorder=0)
    style_axis(ax)


def make_figure3() -> None:
    frame = pd.read_csv(
        RESULTS / "donor_acute_chronic_concordance_v1.tsv",
        sep="\t",
    ).set_index("gene")

    selected = SHARED_GENES + OPPOSITE_GENES
    source = frame.loc[selected].reset_index()
    source.to_csv(
        RESULTS / "figure3_key_gene_effect_sizes_v1.tsv",
        sep="\t",
        index=False,
    )

    fig = plt.figure(figsize=(6.7, 6.5))
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.25, 1],
        hspace=0.42,
        left=0.17,
        right=0.96,
        top=0.92,
        bottom=0.10,
    )
    ax1 = fig.add_subplot(gs[0])
    forest_panel(
        ax1,
        frame,
        SHARED_GENES,
        "A  Direction-concordant genes",
    )
    ax1.set_xlim(-6.2, 13.0)
    ax1.axhline(2.5, color="#BCC4CB", lw=0.6, ls=":")
    ax1.text(
        0.99,
        0.94,
        "higher in both",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        color="#555555",
    )
    ax1.text(
        0.99,
        0.47,
        "lower in both",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        color="#555555",
    )
    ax1.legend(
        frameon=False,
        loc="lower right",
        ncol=2,
        fontsize=6.4,
        handlelength=1.0,
        columnspacing=0.9,
    )

    ax2 = fig.add_subplot(gs[1])
    forest_panel(
        ax2,
        frame,
        OPPOSITE_GENES,
        "B  Direction-opposite genes",
    )
    ax2.set_xlim(-4.6, 4.7)

    fig.text(
        0.01,
        0.018,
        "Points are donor-level log2 fold changes; horizontal lines are 95% Wald confidence intervals. "
        "The x-axis scales differ between panels.",
        fontsize=5.8,
        color="#555555",
    )
    for suffix in ["png", "svg"]:
        fig.savefig(
            FIGURES / f"Figure3_key_gene_effect_sizes.{suffix}",
            dpi=300 if suffix == "png" else None,
            facecolor="white",
        )
    plt.close(fig)


def make_supplementary_figure_s1() -> None:
    qc = pd.read_csv(
        RESULTS / "donor_qc_threshold_sensitivity_v1.tsv",
        sep="\t",
    )
    qc["scenario_label"] = qc["scenario"].map(SCENARIO_LABELS)
    qc = qc.set_index("scenario").loc[SCENARIO_ORDER].reset_index()

    fig = plt.figure(figsize=(6.7, 7.3))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[0.9, 1.2, 1.0],
        hspace=0.92,
        left=0.18,
        right=0.96,
        top=0.94,
        bottom=0.07,
    )

    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(qc))
    width = 0.34
    ax1.bar(
        x - width / 2,
        qc["normal_cells"],
        width,
        color=ACUTE_COLOR,
        label="Normal",
    )
    ax1.bar(
        x + width / 2,
        qc["tendinopathy_cells"],
        width,
        color=CHRONIC_COLOR,
        label="Tendinopathy",
    )
    for xi, value in zip(x - width / 2, qc["normal_cells"]):
        ax1.text(xi, value + 80, f"{int(value):,}", ha="center", va="bottom", fontsize=5.8)
    for xi, value in zip(x + width / 2, qc["tendinopathy_cells"]):
        ax1.text(xi, value + 80, f"{int(value):,}", ha="center", va="bottom", fontsize=5.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(qc["scenario_label"], fontsize=6.2)
    ax1.set_ylabel("Retained cells")
    ax1.set_title("A  Cells retained after QC", loc="left", fontsize=9, fontweight="bold")
    ax1.legend(frameon=False, fontsize=6.2, loc="upper right", ncol=2)
    ax1.set_ylim(0, float(qc[["normal_cells", "tendinopathy_cells"]].to_numpy().max()) * 1.18)
    style_axis(ax1)

    ax2 = fig.add_subplot(gs[1])
    classes = [
        ("shared_up", "Shared up", "#C63C4B"),
        ("shared_down", "Shared down", "#286B9B"),
        ("acute_only_up", "Acute up", "#E4A04A"),
        ("acute_only_down", "Acute down", "#7A8CC8"),
        ("tendinopathy_only_up", "Tendinopathy up", "#7A9E45"),
        ("tendinopathy_only_down", "Tendinopathy down", "#64A7A1"),
        ("direction_opposite", "Opposite", "#8E5AA9"),
    ]
    left = np.zeros(len(qc))
    y = np.arange(len(qc))
    for column, label, color in classes:
        values = qc[column].to_numpy()
        ax2.barh(y, values, left=left, color=color, label=label, height=0.62)
        left += values
    ax2.set_yticks(y)
    ax2.set_yticklabels(qc["scenario_label"], fontsize=6.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Classified genes")
    ax2.set_title(
        "B  Cross-context classes across QC scenarios",
        loc="left",
        fontsize=9,
        fontweight="bold",
    )
    ax2.legend(
        frameon=False,
        fontsize=5.4,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        columnspacing=0.8,
        handlelength=1.0,
    )
    style_axis(ax2)

    ax3 = fig.add_subplot(gs[2])
    class_colors = {"shared_up": "#C63C4B", "shared_down": "#286B9B"}
    class_text = {"shared_up": "Up", "shared_down": "Down"}
    for row_index, gene in enumerate(SHARED_GENES):
        for column_index, scenario in enumerate(SCENARIO_ORDER):
            cell = qc[qc["scenario"].eq(scenario)].iloc[0]["key_gene_classes"]
            value = next(
                item.split("=", 1)[1]
                for item in str(cell).split(";")
                if item.split("=", 1)[0] == gene
            )
            ax3.add_patch(
                Rectangle(
                    (column_index - 0.46, row_index - 0.42),
                    0.92,
                    0.84,
                    facecolor=class_colors[value],
                    edgecolor="white",
                    linewidth=1.0,
                    alpha=0.9,
                )
            )
            ax3.text(
                column_index,
                row_index,
                class_text[value],
                ha="center",
                va="center",
                color="white",
                fontsize=6.2,
                fontweight="bold",
            )
    ax3.set_xlim(-0.55, len(SCENARIO_ORDER) - 0.45)
    ax3.set_ylim(len(SHARED_GENES) - 0.5, -0.5)
    ax3.set_xticks(range(len(SCENARIO_ORDER)))
    ax3.set_xticklabels(
        [SCENARIO_LABELS[s] for s in SCENARIO_ORDER],
        fontsize=6.2,
    )
    ax3.set_yticks(range(len(SHARED_GENES)))
    ax3.set_yticklabels(SHARED_GENES, fontsize=7)
    ax3.set_title("C  Key-gene direction stability", loc="left", fontsize=9, fontweight="bold")
    ax3.tick_params(length=0)
    for spine in ax3.spines.values():
        spine.set_visible(False)

    fig.text(
        0.01,
        0.012,
        "QC label format: minimum detected genes / minimum dominant-hashtag fraction. "
        "Direction classes use FDR < 0.05, |log2FC| ≥ 1 and base mean ≥ 20.",
        fontsize=5.7,
        color="#555555",
    )

    for suffix in ["png", "svg"]:
        fig.savefig(
            FIGURES / f"Supplementary_Figure_S1_QC_sensitivity.{suffix}",
            dpi=300 if suffix == "png" else None,
            facecolor="white",
        )
    figure_pdf = FIGURES / "Supplementary_Figure_S1_QC_sensitivity.pdf"
    fig.savefig(figure_pdf, facecolor="white")
    plt.close(fig)


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.linewidth": 0.7,
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#111111",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 150,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_figure3()
    make_supplementary_figure_s1()
    print("Figure 3 and Supplementary Figure S1 generated")


if __name__ == "__main__":
    main()
