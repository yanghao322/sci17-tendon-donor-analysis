from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

PAIRS = [
    ("IL6", "IL6R"),
    ("IL6", "IL6ST"),
    ("CXCL1", "CXCR2"),
    ("CCL2", "CCR2"),
    ("POSTN", "ITGAV"),
    ("POSTN", "ITGB1"),
    ("POSTN", "ITGB3"),
    ("POSTN", "ITGB5"),
    ("SERPINE1", "PLAUR"),
    ("TGFB1", "TGFBR1"),
    ("TGFB1", "TGFBR2"),
    ("THBS1", "CD36"),
    ("THBS1", "ITGB1"),
]


def main() -> None:
    rows = []
    for dataset in ["acute", "chronic"]:
        frame = pd.read_csv(
            RESULTS / f"donor_log_cpm_{dataset}_v1.tsv",
            sep="\t",
            index_col=0,
        )
        condition = frame.pop("condition")
        normal_samples = condition.index[condition.eq("normal")]
        case_samples = condition.index[condition.ne("normal")]

        for ligand, receptor in PAIRS:
            row = {
                "dataset": dataset,
                "ligand": ligand,
                "receptor": receptor,
            }
            for gene in [ligand, receptor]:
                present = gene in frame.columns
                row[f"{gene}_present"] = present
                if not present:
                    row[f"{gene}_normal_median_log_cpm"] = None
                    row[f"{gene}_case_median_log_cpm"] = None
                    row[f"{gene}_detected_all_samples"] = False
                    continue
                values = frame[gene]
                row[f"{gene}_normal_median_log_cpm"] = float(
                    values.loc[normal_samples].median()
                )
                row[f"{gene}_case_median_log_cpm"] = float(
                    values.loc[case_samples].median()
                )
                row[f"{gene}_detected_all_samples"] = bool(values.gt(0).all())
            row["pair_detected_all_samples"] = bool(
                row[f"{ligand}_detected_all_samples"]
                and row[f"{receptor}_detected_all_samples"]
            )
            rows.append(row)

    output = pd.DataFrame(rows)
    output.to_csv(
        RESULTS / "donor_ligand_receptor_expression_v1.tsv",
        sep="\t",
        index=False,
    )
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
