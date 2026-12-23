from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t, ttest_rel
from statsmodels.stats.multitest import multipletests

from validate_gse26051_panel import (
    ANNOT,
    EXPECTED_SIGN,
    PANEL,
    RAW,
    RESULTS,
    parse_platform_annotation,
    parse_series_matrix,
)


PROBE_MAP = RESULTS / "gse26051_validation_probe_map_v1.tsv"
SITE_OUTPUT = RESULTS / "gse26051_validation_site_concordance_v1.tsv"
GENE_OUTPUT = RESULTS / "gse26051_validation_subset_gene_effects_v1.tsv"
INFLUENCE_OUTPUT = RESULTS / "gse26051_validation_composite_influence_v1.tsv"
SUMMARY_OUTPUT = RESULTS / "gse26051_validation_site_composite_summary_v1.json"


def normalize_site(value: str) -> str:
    site = str(value).removeprefix("Tendon;").strip()
    if site == "Suspraspinatus":
        site = "Supraspinatus"
    return site


def selected_probes() -> dict[str, str]:
    frame = pd.read_csv(PROBE_MAP, sep="\t")
    frame = frame[frame["selected_max_mean"].astype(str).str.lower().eq("true")]
    return dict(zip(frame["gene"].astype(str), frame["probe_id"].astype(str)))


def paired_gene_test(frame: pd.DataFrame, gene: str) -> dict[str, float | int | str | bool]:
    normal = frame[f"{gene}_normal"].to_numpy(dtype=float)
    lesional = frame[f"{gene}_lesional"].to_numpy(dtype=float)
    difference = lesional - normal
    n = len(difference)
    mean = float(difference.mean())
    sd = float(difference.std(ddof=1))
    se = sd / np.sqrt(n)
    ci_low = mean - t.ppf(0.975, n - 1) * se
    ci_high = mean + t.ppf(0.975, n - 1) * se
    test = ttest_rel(lesional, normal)
    expected_sign = EXPECTED_SIGN[PANEL[gene]]
    return {
        "gene": gene,
        "n_pairs": n,
        "mean_log2_difference": mean,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_dz": mean / sd if sd else np.nan,
        "t_statistic": float(test.statistic),
        "pvalue_two_sided": float(test.pvalue),
        "direction_concordant": bool(np.sign(mean) == expected_sign),
    }


def composite_test(frame: pd.DataFrame, genes: list[str]) -> dict[str, float | int]:
    up = [gene for gene in genes if PANEL[gene] == "up"]
    down = [gene for gene in genes if PANEL[gene] == "down"]
    score = (
        frame[[f"{gene}_lesional_z" for gene in up]].mean(axis=1)
        - frame[[f"{gene}_normal_z" for gene in up]].mean(axis=1)
    ) - (
        frame[[f"{gene}_lesional_z" for gene in down]].mean(axis=1)
        - frame[[f"{gene}_normal_z" for gene in down]].mean(axis=1)
    )
    difference = score.to_numpy(dtype=float)
    n = len(difference)
    mean = float(difference.mean())
    sd = float(difference.std(ddof=1))
    se = sd / np.sqrt(n)
    ci_low = mean - t.ppf(0.975, n - 1) * se
    ci_high = mean + t.ppf(0.975, n - 1) * se
    test = ttest_rel(score.to_numpy(dtype=float), np.zeros(n))
    return {
        "n_pairs": n,
        "mean_score_difference": mean,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_dz": mean / sd if sd else np.nan,
        "t_statistic": float(test.statistic),
        "pvalue_two_sided": float(test.pvalue),
    }


def main() -> None:
    metadata, expression = parse_series_matrix(RAW)
    annotation = parse_platform_annotation(ANNOT)
    probes = selected_probes()
    missing = set(PANEL).difference(probes)
    if missing:
        raise ValueError(f"Missing selected probes: {sorted(missing)}")

    expression_log2 = np.log2(expression.clip(lower=0) + 1.0)
    records = []
    for _, row in metadata.iterrows():
        record = row.to_dict()
        for gene, probe in probes.items():
            record[f"{gene}_expression"] = float(
                expression_log2.loc[probe, record["sample_id"]]
            )
        records.append(record)
    sample_table = pd.DataFrame(records)
    sample_table["site"] = sample_table["tissue"].map(normalize_site)

    wide = sample_table.pivot_table(
        index="donor",
        columns="condition",
        values=[f"{gene}_expression" for gene in PANEL],
        aggfunc="first",
    )
    sites = sample_table.pivot(index="donor", columns="condition", values="site")
    site_table = pd.DataFrame(
        {
            "donor": sites.index.astype(str),
            "non_lesional_site": sites["normal"].to_numpy(),
            "lesional_site": sites["tendinopathy"].to_numpy(),
        }
    )
    site_table["site_concordant"] = (
        site_table["non_lesional_site"] == site_table["lesional_site"]
    )
    site_table.to_csv(SITE_OUTPUT, sep="\t", index=False)

    long = pd.DataFrame(
        {
            "donor": wide.index,
            **{
                f"{gene}_{'lesional' if condition == 'tendinopathy' else condition}": wide[
                    (f"{gene}_expression", condition)
                ].to_numpy()
                for gene in PANEL
                for condition in ["normal", "tendinopathy"]
            },
        }
    )
    long = long.merge(
        site_table[["donor", "site_concordant"]],
        on="donor",
        how="left",
    )
    for gene in PANEL:
        all_values = pd.concat(
            [long[f"{gene}_normal"], long[f"{gene}_lesional"]],
            ignore_index=True,
        )
        mean = all_values.mean()
        sd = all_values.std(ddof=0)
        long[f"{gene}_normal_z"] = (long[f"{gene}_normal"] - mean) / sd
        long[f"{gene}_lesional_z"] = (
            long[f"{gene}_lesional"] - mean
        ) / sd

    subsets = {
        "all_pairs": long,
        "site_concordant": long[long["site_concordant"]].copy(),
        "site_discordant": long[~long["site_concordant"]].copy(),
    }

    gene_rows = []
    for subset_name, subset in subsets.items():
        subset_results = []
        for gene in PANEL:
            result = paired_gene_test(subset, gene)
            result["subset"] = subset_name
            subset_results.append(result)
        subset_frame = pd.DataFrame(subset_results)
        subset_frame["fdr_two_sided"] = multipletests(
            subset_frame["pvalue_two_sided"],
            method="fdr_bh",
        )[1]
        gene_rows.append(subset_frame)
    gene_effects = pd.concat(gene_rows, ignore_index=True)
    gene_effects.to_csv(GENE_OUTPUT, sep="\t", index=False)

    composite_rows = []
    for subset_name, subset in subsets.items():
        result = composite_test(subset, list(PANEL))
        result["subset"] = subset_name
        composite_rows.append(result)

    influence_rows = []
    for removed_gene in PANEL:
        retained = [gene for gene in PANEL if gene != removed_gene]
        result = composite_test(long, retained)
        result.update(
            {
                "analysis": "leave_one_gene_out",
                "removed_gene": removed_gene,
            }
        )
        influence_rows.append(result)
    for donor in long["donor"]:
        subset = long[long["donor"].ne(donor)]
        result = composite_test(subset, list(PANEL))
        result.update(
            {
                "analysis": "leave_one_pair_out",
                "removed_gene": "",
                "removed_donor": donor,
            }
        )
        influence_rows.append(result)
    influence = pd.DataFrame(influence_rows)
    influence.to_csv(INFLUENCE_OUTPUT, sep="\t", index=False)

    composite_difference = (
        (
            long[[f"{gene}_lesional_z" for gene in PANEL if PANEL[gene] == "up"]].mean(axis=1)
            - long[[f"{gene}_normal_z" for gene in PANEL if PANEL[gene] == "up"]].mean(axis=1)
        )
        - (
            long[[f"{gene}_lesional_z" for gene in PANEL if PANEL[gene] == "down"]].mean(axis=1)
            - long[[f"{gene}_normal_z" for gene in PANEL if PANEL[gene] == "down"]].mean(axis=1)
        )
    )
    correlation_rows = []
    for gene in PANEL:
        correlation_rows.append(
            {
                "gene": gene,
                "pearson_r_with_composite_difference": float(
                    pearsonr(
                        long[f"{gene}_lesional_z"] - long[f"{gene}_normal_z"],
                        composite_difference,
                    ).statistic
                ),
            }
        )
    correlation = pd.DataFrame(correlation_rows)

    leave_pair = influence[influence["analysis"].eq("leave_one_pair_out")]
    leave_gene = influence[influence["analysis"].eq("leave_one_gene_out")]
    summary = {
        "dataset": "GSE26051",
        "site_concordant_pairs": int(site_table["site_concordant"].sum()),
        "site_discordant_pairs": int((~site_table["site_concordant"]).sum()),
        "composite_definition": (
            "Mean z-score of POSTN, SFRP2 and DCBLD2 minus the mean z-score of "
            "FBLN1, CLU, COMP and THBS4; gene-wise differences were standardized "
            "across all 46 arrays."
        ),
        "composite_results": composite_rows,
        "leave_one_pair_out_range": {
            "mean_score_difference_min": float(
                leave_pair["mean_score_difference"].min()
            ),
            "mean_score_difference_max": float(
                leave_pair["mean_score_difference"].max()
            ),
            "pvalue_two_sided_max": float(leave_pair["pvalue_two_sided"].max()),
        },
        "leave_one_gene_out_range": {
            "mean_score_difference_min": float(
                leave_gene["mean_score_difference"].min()
            ),
            "mean_score_difference_max": float(
                leave_gene["mean_score_difference"].max()
            ),
            "pvalue_two_sided_max": float(leave_gene["pvalue_two_sided"].max()),
        },
        "gene_correlation_with_composite_difference": correlation.to_dict(
            orient="records"
        ),
        "interpretation": (
            "The all-pair result is the primary descriptive validation. "
            "The site-concordant subset is a sensitivity analysis and is not "
            "powered for confirmatory inference."
        ),
    }
    SUMMARY_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
