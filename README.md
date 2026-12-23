# Analysis code and derived result tables

This archive supports the donor-level secondary analysis and reproducibility assessment reported in F1000Research manuscript v3.2. It contains the analysis scripts, tests, derived result tables and source manifests for:

- the acute quadriceps tendon discovery analysis;
- the stretched tendon progenitor cell discovery analysis; and
- the separate GSE26051 chronic-tendinopathy directional check.

It does not redistribute raw human transcriptomic data.

## Environment

- Python 3.13
- anndata 0.14.0
- pandas 3.1.2
- NumPy 2.5.5
- SciPy 1.18.1
- PyDESeq2 0.7.0
- Matplotlib 3.11.2
- Seaborn 0.13.2
- statsmodels 0.15.0
- requests 2.34.2

## Inputs

Create the project-level `scripts/`, `data/raw/`, `data/reference/`, `data/processed/`, `results/` and `figures/` directories before running the commands below. Download the public source files described in:

- `data/reference/single_cell_source_manifest_v1.tsv`
- `data/reference/gse26051_source_manifest_v1.tsv`

Place downloaded files at the paths expected by the scripts. For GSE150482, the script expects the downloaded 10x expression and cell-hashing files under `data/raw/tendon_gse150482/`.

## Reproduction sequence

Run the commands from the project root with the included directories and downloaded inputs in place.

### 1. Prepare the stretched GSE150482 experiment

```bash
python scripts/prepare_stretched_gse150482.py
```

### 2. Build donor-level pseudobulk inputs

```bash
python scripts/build_donor_pseudobulk.py
```

### 3. Run donor-level differential expression and cross-context summaries

```bash
python scripts/run_donor_deseq2.py
python scripts/test_cross_context_concordance.py
python scripts/test_gene_property_matched_concordance.py
python scripts/test_cross_context_effect_difference.py
```

### 4. Run pathway, ligand-receptor and sensitivity analyses

Pathway enrichment queries Enrichr and therefore requires network access.

```bash
python scripts/enrich_donor_programs.py
python scripts/donor_ligand_receptor_support.py
python scripts/run_qc_threshold_sensitivity.py
python scripts/run_acute_qc_sensitivity.py
python scripts/run_donor_resampling_sensitivity.py
```

### 5. Generate the donor-level figures and precision summary

```bash
python scripts/make_donor_figures.py
python scripts/make_figure3_and_s1.py
python scripts/summarize_small_sample_precision.py
```

### 6. Run the separate GSE26051 chronic-tissue directional check

```bash
python scripts/validate_gse26051_panel.py
python scripts/validate_gse26051_site_sensitivity.py
```

### 7. Run the included tests

```bash
python -m pytest -q \
  tests/test_donor_analysis.py \
  tests/test_gene_property_concordance.py \
  tests/test_gse26051_site_sensitivity.py \
  tests/test_gse26051_validation.py \
  tests/test_small_sample_precision.py
```

## Analysis notes

- The analysis unit for the primary contrasts is the donor pseudobulk sample, not the individual cell.
- GSE150482 stretched cells require at least 1,400 detected genes and a dominant hashtag fraction of at least 0.5.
- The primary cross-context classification threshold is FDR < 0.05, absolute log2 fold change >= 1 and base mean >= 20.
- Genes were aggregated by unique gene symbol; duplicated features were summed.
- No imputation was performed. Analyses used observed donor pseudobulk counts and retained features meeting the prespecified count filter.
- The cross-context classes describe direction-concordant threshold crossings in two separately fitted models. They do not test persistence, causal effects or equality of effect magnitudes.
- The GSE26051 analysis assesses directional tissue-level support and anatomical-site sensitivity. It is not independent confirmation of a fibroblast programme.
- Derived tables are provided to support auditing of the manuscript and are not substitutes for the original public source data.

## License

The analysis scripts, tests and other material in this archive are licensed under the MIT License. The full licence text is in `LICENSE`.

The licence does not grant rights to redistribute the original human transcriptomic data, which remain subject to their source repositories' terms.
