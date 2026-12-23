from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t, ttest_rel
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/tendon_gse26051/GSE26051_series_matrix.txt.gz"
ANNOT = ROOT / "data/reference/platform_annotations/GPL570.annot.gz"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

PANEL = {
    "POSTN": "up",
    "SFRP2": "up",
    "DCBLD2": "up",
    "FBLN1": "down",
    "CLU": "down",
    "COMP": "down",
    "THBS4": "down",
}

EXPECTED_SIGN = {"up": 1.0, "down": -1.0}
UP_COLOR = "#C63C4B"
DOWN_COLOR = "#286B9B"
NEUTRAL = "#7A7F85"


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.7, length=3)


def parse_series_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata: dict[str, list[str]] = {}
    characteristics: list[list[str]] = []
    table_lines: list[str] = []
    in_table = False

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                in_table = False
                continue
            if in_table:
                table_lines.append(line)
                continue
            if not line.startswith("!Sample_"):
                continue
            key, *values = next(csv.reader([line], delimiter="\t"))
            cleaned = [value.strip().strip('"') for value in values]
            if key == "!Sample_characteristics_ch1":
                characteristics.append(cleaned)
            else:
                metadata[key] = cleaned

    if not table_lines:
        raise ValueError("No series-matrix expression table found")

    sample_ids = list(metadata["!Sample_geo_accession"])
    titles = list(metadata["!Sample_title"])
    if len(sample_ids) != len(titles):
        raise ValueError("Sample accession and title lengths differ")

    sample_metadata = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "sample_title": titles,
        }
    )
    characteristic_fields: dict[str, list[str | None]] = {}
    for values in characteristics:
        for index, value in enumerate(values):
            if ":" not in value:
                continue
            key, parsed = value.split(":", 1)
            key = key.strip().lower().replace(" ", "_")
            characteristic_fields.setdefault(key, [None] * len(sample_ids))
            characteristic_fields[key][index] = parsed.strip()
    for key, values in characteristic_fields.items():
        sample_metadata[key] = values

    required = {"donor", "disease_state"}
    missing = required.difference(sample_metadata.columns)
    if missing:
        raise ValueError(f"Missing required sample fields: {sorted(missing)}")

    sample_metadata["condition"] = sample_metadata["disease_state"].map(
        {"Non-lesional": "normal", "Lesional": "tendinopathy"}
    )
    if sample_metadata["condition"].isna().any():
        raise ValueError("Unexpected disease_state labels")

    expression = pd.read_csv(
        io.StringIO("\n".join(table_lines)),
        sep="\t",
    ).set_index("ID_REF")
    expression.columns = [str(column).strip().strip('"') for column in expression.columns]
    expression = expression.apply(pd.to_numeric, errors="coerce")
    if set(expression.columns) != set(sample_ids):
        raise ValueError("Expression columns do not match sample accessions")
    expression = expression.loc[:, sample_ids]

    return sample_metadata, expression


def parse_platform_annotation(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header: list[str] | None = None
        for row in reader:
            if not row:
                continue
            if row[0] == "ID":
                header = row
                continue
            if header is None:
                continue
            if len(row) < len(header):
                continue
            record = dict(zip(header, row))
            symbol = (
                record.get("Gene symbol")
                or record.get("Gene Symbol")
                or record.get("gene symbol")
                or ""
            ).strip()
            if symbol:
                rows.append(
                    {
                        "probe_id": record["ID"].strip(),
                        "gene_symbol_raw": symbol,
                    }
                )
    if not rows:
        raise ValueError("No annotated probes parsed from GPL570")
    annotation = pd.DataFrame(rows)
    annotation["gene_symbols"] = annotation["gene_symbol_raw"].str.split(" /// ")
    return annotation


def donor_pairs(sample_metadata: pd.DataFrame) -> list[tuple[str, str, str]]:
    indexed = sample_metadata.set_index("sample_id")
    pairs: list[tuple[str, str, str]] = []
    for donor, group in indexed.groupby("donor", sort=False):
        if len(group) != 2:
            raise ValueError(f"Donor {donor} does not have exactly two samples")
        by_condition = group["condition"].to_dict()
        if set(by_condition.values()) != {"normal", "tendinopathy"}:
            raise ValueError(f"Donor {donor} lacks one condition")
        normal_id = next(
            sample_id
            for sample_id, condition in by_condition.items()
            if condition == "normal"
        )
        tendinopathy_id = next(
            sample_id
            for sample_id, condition in by_condition.items()
            if condition == "tendinopathy"
        )
        pairs.append((str(donor), normal_id, tendinopathy_id))
    return pairs


def build_pair_table(
    sample_metadata: pd.DataFrame,
    expression: pd.DataFrame,
    probes: dict[str, str],
) -> pd.DataFrame:
    indexed = sample_metadata.set_index("sample_id")
    for probe_id in probes.values():
        if probe_id not in expression.index:
            raise ValueError(f"Selected probe {probe_id} is absent from expression matrix")

    pairs = []
    for sample_id, row in indexed.iterrows():
        record = row.to_dict()
        record["sample_id"] = sample_id
        record["log2_expression"] = np.nan
        pairs.append(record)
    pair_table = pd.DataFrame(pairs)

    for gene, probe_id in probes.items():
        values = expression.loc[probe_id]
        pair_table[gene] = pair_table["sample_id"].map(values)
    return pair_table


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    sample_metadata, expression = parse_series_matrix(RAW)
    annotation = parse_platform_annotation(ANNOT)

    candidate_annotation = annotation[
        annotation["gene_symbols"].apply(
            lambda symbols: any(gene in symbols for gene in PANEL)
        )
    ].copy()
    candidate_annotation["mapped_gene"] = candidate_annotation["gene_symbols"].apply(
        lambda symbols: next(gene for gene in PANEL if gene in symbols)
    )
    candidate_annotation = candidate_annotation[
        candidate_annotation["probe_id"].isin(expression.index)
    ]
    if candidate_annotation.empty:
        raise ValueError("No candidate-gene probes mapped to GSE26051")

    expression_log2 = np.log2(expression.clip(lower=0) + 1.0)
    pairs = donor_pairs(sample_metadata)
    normal_ids = [normal_id for _, normal_id, _ in pairs]
    tendinopathy_ids = [tendinopathy_id for _, _, tendinopathy_id in pairs]
    probe_sensitivity_rows = []
    for _, row in candidate_annotation.iterrows():
        gene = str(row["mapped_gene"])
        probe_id = str(row["probe_id"])
        probe_normal = expression_log2.loc[probe_id, normal_ids].to_numpy(dtype=float)
        probe_tendinopathy = expression_log2.loc[
            probe_id, tendinopathy_ids
        ].to_numpy(dtype=float)
        probe_difference = probe_tendinopathy - probe_normal
        probe_test = ttest_rel(probe_tendinopathy, probe_normal)
        probe_sensitivity_rows.append(
            {
                "gene": gene,
                "probe_id": probe_id,
                "probe_mean_log2_expression": float(
                    expression_log2.loc[probe_id].mean()
                ),
                "paired_log2_difference": float(np.mean(probe_difference)),
                "pvalue_two_sided": float(probe_test.pvalue),
                "direction_concordant": bool(
                    np.sign(np.mean(probe_difference))
                    == EXPECTED_SIGN[PANEL[gene]]
                ),
            }
        )
    probe_sensitivity = pd.DataFrame(probe_sensitivity_rows)
    probe_sensitivity.to_csv(
        RESULTS / "gse26051_validation_probe_sensitivity_v1.tsv",
        sep="\t",
        index=False,
    )

    probe_rows = []
    selected_probes: dict[str, str] = {}
    for gene in PANEL:
        probe_ids = candidate_annotation.loc[
            candidate_annotation["mapped_gene"].eq(gene), "probe_id"
        ].drop_duplicates()
        if probe_ids.empty:
            continue
        mean_expression = expression_log2.loc[probe_ids].mean(axis=1)
        selected_probe = str(mean_expression.idxmax())
        selected_probes[gene] = selected_probe
        for probe_id in probe_ids:
            probe_rows.append(
                {
                    "gene": gene,
                    "probe_id": probe_id,
                    "mean_log2_expression": float(mean_expression.loc[probe_id]),
                    "selected_max_mean": probe_id == selected_probe,
                }
            )

    if set(selected_probes) != set(PANEL):
        missing = sorted(set(PANEL).difference(selected_probes))
        raise ValueError(f"No evaluable probe for: {missing}")

    pair_table = build_pair_table(sample_metadata, expression, selected_probes)
    sample_metadata.to_csv(
        RESULTS / "gse26051_validation_sample_metadata_v1.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(probe_rows).sort_values(["gene", "selected_max_mean", "probe_id"]).to_csv(
        RESULTS / "gse26051_validation_probe_map_v1.tsv",
        sep="\t",
        index=False,
    )

    wide = pair_table.pivot_table(
        index="donor",
        columns="condition",
        values=list(PANEL),
        aggfunc="first",
    )
    if wide.isna().any().any():
        raise ValueError("Missing paired expression values")

    gene_rows = []
    for gene, expected_direction in PANEL.items():
        normal = np.log2(wide[(gene, "normal")].to_numpy() + 1.0)
        lesional = np.log2(wide[(gene, "tendinopathy")].to_numpy() + 1.0)
        difference = lesional - normal
        n = len(difference)
        mean_difference = float(np.mean(difference))
        sd_difference = float(np.std(difference, ddof=1))
        se = sd_difference / np.sqrt(n)
        ci_low = mean_difference - t.ppf(0.975, n - 1) * se
        ci_high = mean_difference + t.ppf(0.975, n - 1) * se
        two_sided = ttest_rel(lesional, normal)
        one_sided_p = (
            two_sided.pvalue / 2
            if np.sign(two_sided.statistic) == EXPECTED_SIGN[expected_direction]
            else 1 - two_sided.pvalue / 2
        )
        gene_rows.append(
            {
                "gene": gene,
                "expected_direction": expected_direction,
                "probe_id": selected_probes[gene],
                "n_pairs": n,
                "mean_log2_normal": float(np.mean(normal)),
                "mean_log2_tendinopathy": float(np.mean(lesional)),
                "paired_log2_difference": mean_difference,
                "paired_difference_ci95_low": ci_low,
                "paired_difference_ci95_high": ci_high,
                "cohens_dz": mean_difference / sd_difference if sd_difference else np.nan,
                "t_statistic": float(two_sided.statistic),
                "pvalue_two_sided": float(two_sided.pvalue),
                "pvalue_one_sided_expected": float(one_sided_p),
                "direction_concordant": bool(
                    np.sign(mean_difference) == EXPECTED_SIGN[expected_direction]
                ),
            }
        )
    gene_effects = pd.DataFrame(gene_rows)
    gene_effects["fdr_two_sided"] = multipletests(
        gene_effects["pvalue_two_sided"],
        method="fdr_bh",
    )[1]
    gene_effects["fdr_one_sided_expected"] = multipletests(
        gene_effects["pvalue_one_sided_expected"],
        method="fdr_bh",
    )[1]
    probe_summary = probe_sensitivity.groupby("gene").agg(
        probe_count=("probe_id", "size"),
        probe_direction_consistency=("direction_concordant", "mean"),
        median_probe_log2_difference=("paired_log2_difference", "median"),
    )
    gene_effects = gene_effects.merge(
        probe_summary,
        left_on="gene",
        right_index=True,
        how="left",
    )
    gene_effects.to_csv(
        RESULTS / "gse26051_validation_gene_effects_v1.tsv",
        sep="\t",
        index=False,
    )

    pair_table_log2 = pair_table.copy()
    for gene, probe_id in selected_probes.items():
        pair_table_log2[gene] = pair_table_log2["sample_id"].map(
            expression_log2.loc[probe_id]
        )
    z = pair_table_log2[list(PANEL)].copy()
    z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=0).replace(0, np.nan)
    up_genes = [gene for gene, direction in PANEL.items() if direction == "up"]
    down_genes = [gene for gene, direction in PANEL.items() if direction == "down"]
    pair_table_log2["panel_score"] = (
        z[up_genes].mean(axis=1) - z[down_genes].mean(axis=1)
    )
    score_wide = pair_table_log2.pivot(
        index="donor",
        columns="condition",
        values="panel_score",
    )
    score_difference = (
        score_wide["tendinopathy"] - score_wide["normal"]
    ).sort_index()
    score_test = ttest_rel(score_wide["tendinopathy"], score_wide["normal"])
    score_one_sided = (
        score_test.pvalue / 2
        if score_test.statistic > 0
        else 1 - score_test.pvalue / 2
    )

    concordant = int(gene_effects["direction_concordant"].sum())
    binomial = binomtest(concordant, len(gene_effects), p=0.5, alternative="greater")
    summary = {
        "dataset": "GSE26051",
        "design": "23 donor-paired non-lesional versus lesional tendon samples",
        "expression_scale": "series-matrix intensities transformed to log2(intensity + 1)",
        "gene_level_test": "two-sided and prespecified one-sided paired t tests across 23 donors",
        "panel_score_scale": (
            "Gene-wise z-scores calculated from log2(intensity + 1) values "
            "across all 46 arrays"
        ),
        "panel_genes": PANEL,
        "n_pairs": int(score_wide.shape[0]),
        "direction_concordant_genes": concordant,
        "direction_concordant_total": int(len(gene_effects)),
        "direction_binomial_p_descriptive": float(binomial.pvalue),
        "panel_score_mean_difference": float(score_difference.mean()),
        "panel_score_t_statistic": float(score_test.statistic),
        "panel_score_pvalue_two_sided": float(score_test.pvalue),
        "panel_score_pvalue_one_sided_expected": float(score_one_sided),
        "genes_fdr_below_0_05_two_sided": int(
            gene_effects["fdr_two_sided"].lt(0.05).sum()
        ),
        "genes_fdr_below_0_05_one_sided_expected": int(
            gene_effects["fdr_one_sided_expected"].lt(0.05).sum()
        ),
        "probe_sensitivity": gene_effects[
            [
                "gene",
                "probe_count",
                "probe_direction_consistency",
                "median_probe_log2_difference",
            ]
        ].to_dict(orient="records"),
        "limitations": [
            "Microarray platform and analysis pipeline differ from the discovery datasets.",
            "Non-lesional and lesional samples were not randomized across array batches, and array-order information is insufficient to model this fully.",
            "The panel validates expression direction in an independent chronic tendinopathy cohort; it does not validate persistence or a shared causal mechanism.",
            "Only 4 of 23 donor pairs have identical non-lesional and lesional anatomical-site labels; 19 pairs are cross-site.",
        ],
    }
    (RESULTS / "gse26051_validation_summary_v1.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(6.7, 5.4))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.15, 0.85],
        wspace=0.58,
        left=0.15,
        right=0.97,
        top=0.90,
        bottom=0.15,
    )

    ax1 = fig.add_subplot(gs[0])
    plot_frame = gene_effects.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_frame))
    for index, row in plot_frame.iterrows():
        expected_color = UP_COLOR if row["expected_direction"] == "up" else DOWN_COLOR
        color = expected_color if row["direction_concordant"] else NEUTRAL
        ax1.errorbar(
            row["paired_log2_difference"],
            y[index],
            xerr=np.array(
                [
                    [
                        row["paired_log2_difference"]
                        - row["paired_difference_ci95_low"]
                    ],
                    [
                        row["paired_difference_ci95_high"]
                        - row["paired_log2_difference"]
                    ],
                ]
            ),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=2.4,
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=3,
        )
        ax1.text(
            row["paired_difference_ci95_high"] + 0.045,
            y[index],
            f"P={row['pvalue_two_sided']:.3f}",
            va="center",
            ha="left",
            fontsize=5.8,
            color="#333333",
        )
    ax1.axvline(0, color="#555555", lw=0.8, ls="--")
    ax1.set_yticks(y)
    ax1.set_yticklabels(plot_frame["gene"])
    ax1.set_xlabel("Paired log2 difference\n(tendinopathy − non-lesional)")
    ax1.set_title(
        "A  Independent GSE26051 validation",
        loc="left",
        fontweight="bold",
        pad=5,
    )
    ax1.grid(axis="x", color="#E4E8EB", lw=0.55, zorder=0)
    xmin = float(gene_effects["paired_difference_ci95_low"].min()) - 0.18
    xmax = float(gene_effects["paired_difference_ci95_high"].max()) + 0.75
    ax1.set_xlim(xmin, xmax)
    style_axis(ax1)

    ax2 = fig.add_subplot(gs[1])
    for donor in score_wide.index:
        ax2.plot(
            [0, 1],
            [score_wide.loc[donor, "normal"], score_wide.loc[donor, "tendinopathy"]],
            color="#B8BEC4",
            lw=0.65,
            alpha=0.75,
            zorder=1,
        )
    means = [
        score_wide["normal"].mean(),
        score_wide["tendinopathy"].mean(),
    ]
    ax2.scatter([0, 1], means, s=38, color=["#6B737B", UP_COLOR], zorder=3)
    ax2.plot([0, 1], means, color="#222222", lw=1.0, zorder=2)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Non-lesional", "Tendinopathy"])
    ax2.set_ylabel("Seven-gene panel score")
    ax2.set_title("B  Donor-paired panel score", loc="left", fontweight="bold", pad=5)
    ax2.text(
        0.03,
        0.97,
        f"Mean Δ = {score_difference.mean():.2f}\n"
        f"P = {score_test.pvalue:.2e}",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
    )
    style_axis(ax2)

    fig.text(
        0.01,
        0.018,
        "Error bars: 95% paired t confidence intervals. Grey lines: individual donors. "
        "Panel score: gene-wise z-scores from log2 intensities.",
        fontsize=5.7,
        color="#555555",
    )
    for suffix in ["png", "svg"]:
        fig.savefig(
            FIGURES / f"Supplementary_Figure_S2_external_validation.{suffix}",
            dpi=300 if suffix == "png" else None,
            facecolor="white",
        )
    pdf_path = FIGURES / "Supplementary_Figure_S2_external_validation.pdf"
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
