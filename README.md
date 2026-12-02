# Synthetic Supply Networks

A PyTorch-based generator for firm-level supply networks calibrated to empirical input–output tables and distributional targets (degrees, strengths, correlations, Hill exponents, and related statistics).

## Overview

This repository builds synthetic supply networks by:

- **Heavy-tailed degrees (Burr XII)**: In- and out-degree sequences are drawn from truncated Burr distributions; parameters are chosen so that mean, log-variance, and Hill exponent match configuration targets.
- **Degree reordering**: `triangular_wedge_matching` reorders degrees; `noise_amount_for_reordering_burrkiko` in `conf/network/default.yaml` controls the wedge noise ($\zeta$; default −0.14).
- **Sparse topology**: A directed configuration model (`igraph`) realizes the degree sequences by sampling an adjacency matrix. 
- **Lognormal fitnesses**: Initial in- and out-fitnesses sequences are correlated lognormals. 
- **Four-parameter edge weights**: Weights use `populate_weights_fourparams` with $\theta_{k,\mathrm{in}}, \theta_{k,\mathrm{out}},\theta_{f,\mathrm{in}}, \theta_{f,\mathrm{out}}$ (defaults in YAML; optimizable via Optuna).
- **IOT consistency**: `scale_by_iot` rescales the firm–firm network so its industry-level aggregate matches the country’s input–output table (`data_iot.load_input_output_table`).
- **Optuna tuning**: `TrainingConfig` drives Optuna search over the four $\theta$ bounds and trial count (`conf/training/default.yaml`). The single-run API is `optuna_search_single_experiment` in `network_generator/optuna_search/search_algo_fourparams.py`; batch replication uses `run_optuna_theta_multiple_experiments` in `run_multiple_times.py`.

**Metrics and diagnostics**: `network_generator/metrics.py` implements degrees, strengths, Hill exponents, OLS/TLS regressions, PageRank, correlations, and related quantities. `diagnostics.compute_network_stats` returns a wide property table for a weighted network.

## Installation

### As a package

To generate networks without the paper's notebooks and scripts (Python ≥ 3.11):

```bash
pip install git+https://github.com/galvinngkw/synthetic_supply_networks
```

```python
from network_generator import generate_synthetic_network

result = generate_synthetic_network("HUN", 2015, num_firms=100_000, seed=1)
```

The package contains no data. On first use it downloads the input-output table it needs (100–200 KB per country) from this repository's GitHub releases, checks it against a checksum pinned in the package, and caches it; see Data below. The default configuration ships inside the package; to change it, pass your own `NetworkConfig`, `TargetConfig` or `TrainingConfig`.

### From a clone (for the paper and development)

Dependencies are declared in `pyproject.toml` (Python ≥ 3.11). The recommended installer is [`uv`](https://docs.astral.sh/uv/); see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) if you do not have it yet.

```bash
git clone https://github.com/galvinngkw/synthetic_supply_networks
cd synthetic_supply_networks
uv sync --group dev --group paper
```

- `uv sync` installs the core scientific stack and the editable `network_generator` package.
- `--group dev` adds Jupyter tooling (`ipykernel`, `jupyterlab`, `notebook`) for `runner.ipynb` and the notebooks under `paper/notebooks/`.
- `--group paper` adds `seaborn` and `SciencePlots` for Overleaf figure helpers under `paper/scripts/`.

Without `uv`, you can install with pip from the same `pyproject.toml`:

```bash
pip install -e .
pip install ipykernel jupyterlab notebook seaborn SciencePlots
```

Key packages and their roles:

- **torch**: sparse tensors throughout the pipeline
- **scipy**: Burr parameter solving (`optimize.root_scalar`, `stats.burr12`)
- **igraph**: configuration model and compute network properties
- **optuna**: $\theta$ hyperparameter search (TPE sampler)
- **tqdm**: progress bars in batch Optuna runs and Overleaf batch scripts
- **pydantic** / **PyYAML**: typed configs loaded from `conf/`
- **seaborn** / **SciencePlots**: publication plotting in the Overleaf helpers (`science` / `nature` styles)

### Data

The generator targets a country's industry × industry input–output table from the OECD ICIO 2021 edition (66 countries, 45 industries, 1995–2018). Each table is the matrix of **total intermediate use**: entry (i, j) is what industry j of the country buys from industry i of every supplier country, domestic and imported, in millions of USD. China's and Mexico's processing-trade splits (CN1/CN2, MX1/MX2) are summed into CHN and MEX; ROW is dropped.

`data_iot.load_input_output_table` finds a table in this order:

1. a local folder of `{COUNTRY_CODE}.pkl` files (a dict year → matrix): the repository's `data/` when running from a clone, or any folder passed as `data_path`. A table file that exists there must be valid and hold the requested year, otherwise loading fails rather than silently using another source; countries without a file fall through. Installed packages have no default folder;
2. the local cache, `~/.cache/synthetic_supply_networks/oecd_icio` (override with `SSN_DATA_CACHE`), re-checked against the pinned manifest on every read;
3. the project mirror, downloaded on first use. The mirror's manifest is checked against the sha256 pinned in `network_generator/oecd_icio/releases.yaml` and every table against that manifest, so a given commit always runs on the same numbers. Mirror tables are `.npz` files read without pickle.

To download tables ahead of time (e.g. before going offline): `python -m network_generator.oecd_icio fetch HUN DEU` (all countries if none given).

If a table is in none of these places, the error message explains how to rebuild it from the raw OECD files (below).

**Editions.** Each OECD edition is a separate release in `network_generator/oecd_icio/releases.yaml`, with its own pinned source files, mirror and cache; choose one with `release=` (`generate_synthetic_network`, `load_input_output_table`) or `--release` on the command line. A local folder is only used for the release named in its `MANIFEST.json` (a folder without one counts as `oecd_icio_2021`), so asking for one edition never returns another's tables.

| Release | Industries | Countries | Years | Notes |
|---|---|---|---|---|
| `oecd_icio_2021` (default) | 45 | 66 | 1995–2018 | used in the paper; cells rounded to 0.1 million USD, as in the tables the paper was run on; CSV checksums pinned per year |
| `oecd_icio_2025` | 50 | 80 | 2006–2022 | release 2, EXT bundles; the 1995–2005 bundles are not registered yet |

The generator does not depend on the number of industries; only the sector labels in the figure scripts under `paper/scripts` assume the 45-industry 2021 list.

#### Rebuilding the tables from the OECD source

The mirror is produced by this same build, and rebuilding is also how to use another edition or a different table definition. OECD's servers usually refuse scripted downloads, so download the CSV bundles from <http://oe.cd/icio> in a browser and pass them in:

```bash
python -m network_generator.oecd_icio build \
    --bundle ~/Downloads/ICIO2021_1995-1999.zip \
    --bundle ~/Downloads/ICIO2021_2015-2018.zip \
    --out data
```

Bundle checksums are pinned in `network_generator/oecd_icio/releases.yaml`; an unpinned or changed bundle stops the build unless you pass `--allow-unpinned` (and then record its sha256 there). Bundles are cached by checksum under `~/.cache/synthetic_supply_networks/oecd_icio` (override with `SSN_DATA_CACHE`). The build writes `data/MANIFEST.json` with the checksums of every source bundle, CSV and output table.

To publish a build to the mirror (maintainers):

```bash
python -m network_generator.oecd_icio package <build> <assets>   # writes {ISO3}.npz + MANIFEST.json, prints its sha256
gh release create data-oecd-icio-2021-v1 --title "OECD ICIO 2021 tables (v1)" \
    --notes "Built by network_generator.oecd_icio; see MANIFEST.json and DATA_NOTICE.md." <assets>/*
```

The tag must match the release's `mirror.url` in `releases.yaml`. Then set that release's `mirror.manifest_sha256` to the printed checksum and commit. A published release is never changed in place: to update the tables, publish a new tag (`-v2`, …), point `mirror.url` at it and pin the new checksum. The `mirror` workflow downloads every pinned release weekly and fails if anything no longer matches.

To check a fresh build against the committed tables, build into another folder and run `python -m network_generator.oecd_icio compare <built> data`. The regression test does the same when `ICIO2021_CSV_DIR` points to a folder of ICIO 2021 CSVs: `ICIO2021_CSV_DIR=... pytest tests/test_oecd_icio.py`.

#### Data terms

The `.pkl` files contain OECD data or reformatted OECD data, and so do the mirror's `.npz` files. Converting the tables does not change the terms applicable to the underlying data, and these files are not covered by the repository's MIT License. See [`data/README.md`](data/README.md) for file-level provenance and [`DATA_NOTICE.md`](DATA_NOTICE.md) for attribution and applicable data terms.

> **Security:** Python pickle files can execute code when loaded. Only load `.pkl` files obtained from a trusted source. Tables downloaded from the mirror are `.npz` files read with `allow_pickle=False` and checked against pinned checksums.

## Configuration

Default parameters live in YAML files under `conf/` and are loaded automatically by `NetworkConfig`, `TargetConfig`, and `TrainingConfig` in `network_generator/config.py`. **Edit these files** to change shared defaults (e.g. country, number of firms, Optuna trial count):

| File | Role |
|------|------|
| `conf/network/default.yaml` | Firms count, country/year, monetary unit, Burr targets and cutoffs, reordering noise $\zeta$, lognormal strength parameters, default $\theta$ values, Hill percentile thresholds |
| `conf/target/default.yaml` | Targets for optimization loss (Hill exponents, moments, correlations, regression slopes, TLS terms) |
| `conf/training/default.yaml` | Optuna: `num_experiments`, `n_trials`, and box constraints for each $\theta$ |

You can also **override YAML defaults in the notebook** by passing arguments when constructing the config objects (arguments take precedence over the YAML files):

```python
network_config = NetworkConfig(num_firms=100_000, country_code="BEL")
target_config = TargetConfig()
training_config = TrainingConfig(n_trials=300)
```

If you change `country_code`, the matching table is taken from `data/` if present, otherwise from the cache or the mirror (see Data).

## Running the project

### Quick start: one call

```python
from network_generator.pipeline import generate_synthetic_network

result = generate_synthetic_network("HUN", 2015, num_firms=100_000, seed=1)
result.iot_report()          # industry aggregate vs the OECD target (incl. flow lost to industry pairs without edges)
result.stats()               # network statistics vs the empirical targets in conf/target
result.save("out/hun_2015")  # edges, firm -> industry map, target table, run.json
```

This fetches the target table (see Data), draws Burr degrees until they pass the paper's acceptance bounds (`DegreeAcceptance`; use `DegreeAcceptance.none()` for small test networks), builds the topology, populates weights and rescales them to the table. Pass `optimize=True` to tune the four weight exponents with Optuna (`conf/training`) instead of using the values in `conf/network`. A 100,000-firm run without Optuna takes about 20 seconds on a laptop.

### Main notebook: `runner.ipynb`

**Quick start:** Open `runner.ipynb` and run every cell from top to bottom. The notebook is self-contained—follow the markdown section headers and inline comments. With default settings you get a full synthetic network (degree sampling → topology → Optuna tuning → IOT-scaled weights → diagnostics and plots). You do not need to edit any code to try it once.

**Changing parameters:** Use the config cell near the top of the notebook (see [Configuration](#configuration) above). Either edit the YAML files under `conf/`, or pass overrides to `NetworkConfig()`, `TargetConfig()`, and `TrainingConfig()` as shown there.

**Pipeline overview** (what the notebook runs, in order):

1. Load configs and target tensors.
2. Sample Burr in-/out-degree sequences; reorder with `triangular_wedge_matching`.
3. Build topology with the directed configuration model; generate initial fitnesses.
4. Load the input–output table and assign firms to industries (proportional to industry sales; rerunning changes the firm–industry map).
5. Run Optuna to tune the four $\theta$ parameters; inspect trial results and plots.
6. Build the final weighted network with `populate_weights_fourparams` and `scale_by_iot` (by default using $\theta$ from `network_config`; you can substitute values from `best_optuna_stats` instead).
7. Run diagnostics and visualizations (`compute_network_stats`, `visualize_network`, heatmaps, IOT comparison, CCDFs).

Degree resampling loops and Optuna with many trials can be slow for large `num_firms`.

### Batch Optuna: `paper/notebooks/runner_for_optuna_multiple_times.ipynb`

Uses `TrainingConfig` and `run_optuna_theta_multiple_experiments` to repeat the random network draw + Optuna many times and aggregate best $\theta$ statistics (see `network_generator/optuna_search/run_multiple_times.py`).

### Other notebooks (under `paper/notebooks/`)

- **`runner_for_systematic_tuning_of_params.ipynb`** – grids over Burr-related controls (e.g. $\alpha$, $\nu$) for degree statistics, and ablation studies.
- **`runner_tuning_zeta_for_reordering_adjmat.ipynb`** – explores the reordering noise parameter $\zeta$.
- **`runner_for_overleaf_maindoc.ipynb`** – builds figures for the main research paper from saved tensors in `paper/artifacts/main_paper/`.
- **`runner_for_overleaf_figures.ipynb`** – builds S.I. tables and figures from experiment outputs under `paper/artifacts/supplementary/experiments_zeta=-0.14/`. Use `generate_multiple_networks_and_save_them` to generate networks and `visualize_network_for_overleaf_si` to plot them. To reproduce Section D of the S.I. from the saved diagnostics, run from the section “Run the remaining cells to reproduce tables and figures in the S.I. Section D Robustness checks” onward (imports and configs above that section are still required).

### Scripts: `paper/scripts/`

- `generate_networks_for_overleaf_figures.py` – batch-generate networks and tabulate properties.
- `visualize_for_overleaf_figures.py` – plotting helpers for main-document and S.I. layouts.
- `diagnostics_latex_table.py`, `best_theta_parameters_latex_table.py`, `robustnesscheck_pos_neg_roundneg_latex_table.py` – convert diagnostic / $\theta$ CSVs results into LaTeX tables.

## Paper artifacts

All publication-related notebooks, scripts, and saved outputs live under `paper/`:

### `paper/artifacts/main_paper/`

Saved network tensors (`.pth`) and example plots (`.png`) used to produce the tables and figures in the **main research paper** (driven by `runner_for_overleaf_maindoc.ipynb`).

### `paper/artifacts/supplementary/experiments_zeta=-0.14/`

Compiled diagnostics CSVs and summary plots from replication experiments (Hungary at several network sizes; different country runs, and $\theta$-variant robustness checks). These are the inputs needed to produce the tables and figures in the **supplementary information** (driven by `runner_for_overleaf_figures.ipynb`).

### `paper/artifacts/tuning_csvs/`

Intermediate CSV outputs from parameter-tuning notebooks:

| File | Typical use |
|------|-------------|
| `zeta_reordering_correlation_sweep.csv` | $\zeta$ reordering / correlation sweeps (`runner_tuning_zeta_for_reordering_adjmat.ipynb`) |
| `best_thetas_200expts_full_bounds_zeta-0.14.csv` | Best $\theta$ aggregates from batch Optuna (full search bounds; reported in S.I.) |
| `best_thetas_200expts_restricted_bounds_zeta-0.14.csv` | Best $\theta$ aggregates under restricted $\theta$ bounds ($\zeta$ = −0.14) |

## Project structure

```
synthetic_supply_networks/
├── conf/
│   ├── network/default.yaml
│   ├── target/default.yaml
│   └── training/default.yaml
├── data/                          # Country IOT .pkl files (e.g. HUN.pkl)
│   └── README.md                   # Data format, provenance, and usage terms
├── network_generator/
│   ├── __init__.py
│   ├── config.py                  # NetworkConfig, TargetConfig, TrainingConfig
│   ├── data_iot.py                # Load IOT, assign firms to industries
│   ├── initialization.py          # Burr degrees, reordering, configuration model, weights
│   ├── metrics.py                 # Network statistics and loss-related quantities
│   ├── diagnostics.py             # compute_network_stats → DataFrame
│   ├── visualization.py           # Network / IOT visualization
│   ├── utils.py                   # firm_model_to_iot, scale_by_iot
│   ├── pipeline.py                # generate_synthetic_network: country/year → synthetic network
│   ├── oecd_icio/                 # OECD ICIO tables: build from raw files, mirror, cache
│   ├── optuna_search/
│   │   ├── search_algo_fourparams.py   # optuna_search_single_experiment
│   │   └── run_multiple_times.py       # run_optuna_theta_multiple_experiments
├── paper/
│   ├── notebooks/                      # Optuna batch, ζ tuning, Burr grids, Overleaf runners
│   ├── scripts/                        # LaTeX tables and publication plotting helpers
│   └── artifacts/
│       ├── main_paper/              # Tensors/plots for main-paper figures
│       ├── supplementary/              # Experiment CSVs/plots for SI figures
│       └── tuning_csvs/                # Intermediate tuning outputs
├── pyproject.toml                 # Project metadata and dependencies
├── DATA_NOTICE.md                 # OECD data licensing and attribution
├── LICENSE                         # MIT License for the source code
├── runner.ipynb                   # Full interactive workflow
└── README.md
```

## Notes

- **Sparse tensors**: The pipeline uses PyTorch sparse COO matrices; very large runs need sufficient RAM and appropriate device usage.
- **Reproducibility**: Firm-to-industry assignment and stochastic degree draws vary unless you fix random seeds everywhere they are used.
- **TrainingConfig naming**: Despite the name, `TrainingConfig` configures **Optuna** (trial counts and $\theta$ bounds), not epoch-based neural network training.
- **$\theta$ sources**: After Optuna, use the returned best $\theta$ in `populate_weights_fourparams` if you want the optimized network; the default `runner.ipynb` cell may still use YAML defaults unless you decide to use the results from `best_optuna_stats`.

## License

Except for third-party materials and data or data-derived artifacts identified
in this repository, the source code is licensed under the
[MIT License](LICENSE).

The MIT License does not apply to the OECD input-output table data stored
under [`data/`](data/), including the `.pkl` files derived from those tables.
The OECD data remains subject to the applicable OECD terms, attribution
requirements, dataset-specific restrictions, and any relevant third-party
rights.

See [`DATA_NOTICE.md`](DATA_NOTICE.md) for data licensing and attribution
information and [`data/README.md`](data/README.md) for file-level provenance.
