# Manufacturing Quality Engineering Toolkit

A Python toolkit for manufacturing quality analytics: process capability, synthetic NCMR generation, messy-data cleanup, Pareto reporting, and guarded exploratory pattern discovery.

This project models a realistic quality-engineering workflow: start with imperfect manufacturing data, preserve the raw audit trail, normalize it for reporting, and produce clear metrics and visuals that support process review.

## What it does

This toolkit provides:

- Cp/Cpk process capability analysis
- synthetic process-measurement data generation
- synthetic NCMR / nonconformance log generation
- controlled messy-data simulation
- raw-vs-clean reporting workflows
- Pareto charts for departments, defect categories, dispositions, and locations
- monthly NCMR trend reporting
- monthly quantity-per-event reporting
- optional KMeans exploratory clustering on grouped NCMR features
- Plotly HTML report exports
- CLI commands, typed config, tests, and reproducible outputs

## Why this project exists

Manufacturing quality data is often stored in spreadsheets and logs that are useful but messy.

Common issues include:

- missing fields
- duplicate rows
- inconsistent category labels
- mixed date formats
- dirty quantity values such as `11 pcs`
- long free-text discrepancy notes
- tolerance values embedded in text
- raw labels that differ from reporting labels

This project demonstrates a practical raw-to-clean workflow for handling that kind of data without losing the original context.

## Core workflows

### Process Capability

The Cpk workflow calculates:

- Cp
- CPU
- CPL
- Cpk
- pass / fail counts
- fail rate
- PPM defective
- status
- diagnosis
- recommendation

Example synthetic result:

```text
Cp  = 1.488
Cpk = 0.726
Fail rate = 1.17%
Status = Not capable

CLI Examples

Run the full smoke test:

python manufacturing_quality_toolkit.py smoke-test \
  --output-dir outputs/smoke \
  --no-parquet \
  --html-only

Generate messy synthetic NCMR data:

python manufacturing_quality_toolkit.py make-fake-ncmr \
  --output outputs/fake_ncmr.csv \
  --rows 500 \
  --scenario brake_focus \
  --chaos-level realistic \
  --export-mode both \
  --no-parquet

Analyze NCMRs in clean reporting mode:

python manufacturing_quality_toolkit.py analyze-ncmr \
  --input outputs/fake_ncmr.csv \
  --output-dir outputs/ncmr_clean \
  --chart-mode clean \
  --no-parquet \
  --html-only

Run guarded cluster EDA:

python manufacturing_quality_toolkit.py cluster-ncmr \
  --input outputs/fake_ncmr.csv \
  --output-dir outputs/clusters \
  --group-by department,discrepancy_categories \
  --chart-mode clean \
  --k-min 2 \
  --k-max 4 \
  --no-parquet \
  --html-only
Project Flow
messy synthetic manufacturing data
        ↓
validated ingestion
        ↓
raw/clean normalization
        ↓
capability and nonconformance metrics
        ↓
Pareto and trend reporting
        ↓
optional guarded pattern discovery
        ↓
HTML report exports
Summary

This project demonstrates a practical manufacturing quality analytics workflow in Python.

It combines process capability analysis, messy NCMR data simulation, raw-to-clean reporting, Pareto visualization, and cautious exploratory clustering into one reproducible CLI-driven toolkit.