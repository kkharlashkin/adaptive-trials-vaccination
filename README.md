# Adaptive trials for vaccination: low regret and valid inference?

A simulation study of whether an adaptive experiment can keep *experiment regret* low (fewer participants on inferior arms) and still give a reliable estimate of the treatment effect. The simulated world is calibrated to the three-arm vaccination chatbot trial in Chaco Province, Argentina (Brown, Barrera et al., 2024, *Nature Human Behaviour* 8).

The write-up is in [`report/report.pdf`](report/report.pdf).

## Contents

- [Research question](#research-question)
- [Simulation design](#simulation-design)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Reproducing the results](#reproducing-the-results)
- [Outputs](#outputs)
- [Settings](#settings)
- [Rendering the report](#rendering-the-report)
- [Code style](#code-style)

## Research question

In a three-arm trial (control, one-way reminder, chatbot), how much experiment regret must be given up to estimate the chatbot-versus-reminder effect

θ = μ<sub>chatbot</sub> − μ<sub>one-way</sub> = 2.25% − 1.26% = 0.99 percentage points

with low bias and nominal 95% coverage?

## Simulation design

| Component | Values |
|---|---|
| True 28-day vaccination rates | control 0.70%, one-way reminder 1.26%, chatbot 2.25% |
| Designs | RCT (equal split), Thompson sampling (TS), TS with a decaying floor b<sup>−0.7</sup>/3 |
| Estimators | difference in means, IPW, AIPW, adaptively weighted AIPW (Hadad et al., 2021) |
| Sample sizes | full trial (N = 249,705) and pilot (N = 25,000) |
| Batches | 10; assignment probabilities are updated after each batch |
| Replications | 2,000 per design and sample size; every estimator is applied to the same simulated trials |
| Performance measures | experiment regret, bias, RMSE, coverage and CI width, each with its Monte Carlo standard error |

## Repository structure

```
adaptive-trials-vaccination/
├── src/adaptive_trials/          the package
│   ├── config.py                 all settings: rates, sample sizes, seed, replications, folders
│   ├── designs.py                RCT, Thompson sampling, Thompson sampling with a floor
│   ├── simulate.py               simulating one trial and all replications
│   ├── estimators.py             the four estimators
│   ├── metrics.py                regret, bias, RMSE, coverage, CI width; Table 1
│   └── plotting.py               chart style, assignment paths, Figure 1
├── scripts/run_simulation.py     runs the full study and saves all outputs
├── notebooks/simulation.ipynb    narrative walk-through; loads the saved outputs
├── report/                       report.qmd (Quarto source), references.bib, report.pdf
├── results/                      simulation output tables (CSV)
├── figures/                      Figure 1
├── pyproject.toml                package metadata and dependencies
├── uv.lock                       exact versions of every dependency
└── .python-version               Python 3.11
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies.

1. Install uv (see the [installation guide](https://docs.astral.sh/uv/getting-started/installation/)).
2. Clone the repository and create the environment:

```bash
git clone https://github.com/kkharlashkin/adaptive-trials-vaccination.git
cd adaptive-trials-vaccination
uv sync
```

`uv sync` creates a `.venv` folder with Python 3.11 and the exact package versions in `uv.lock`, and installs the `adaptive_trials` package into it. If Python 3.11 is not installed, uv downloads it.

## Reproducing the results

Run the full simulation (about 5 minutes on a laptop):

```bash
uv run python scripts/run_simulation.py
```

All randomness comes from one seed (`SEED` in `config.py`), so the results are identical on every run.

To view the narrative walk-through, open `notebooks/simulation.ipynb` in VS Code (kernel: `.venv`) or run `uv run jupyter lab notebooks/simulation.ipynb`. The notebook does not re-run the simulation; it loads the outputs in `results/`.

## Outputs

| File | Contents |
|---|---|
| `results/results.csv` | one row per trial and estimator: estimate, standard error, experiment regret |
| `results/summary.csv` | bias, RMSE, coverage and CI width with Monte Carlo standard errors, per sample size, design and estimator |
| `results/table1_price_list.csv` | Table 1 of the report: regret next to coverage and CI width for difference in means and AW-AIPW |
| `figures/fig1_bias_coverage.pdf` | Figure 1 of the report: bias and coverage by estimator, design and sample size |

## Settings

All settings are in `src/adaptive_trials/config.py`. For a quick test, set `QUICK_RUN = True`: the script then runs 200 replications (about 30 seconds) instead of 2,000.

## Rendering the report

Rendering the PDF needs [Quarto](https://quarto.org/docs/get-started/) and a LaTeX distribution (`quarto install tinytex`). Run the simulation first, then:

```bash
uv run quarto render report/report.qmd
```

## Code style

The code follows PEP 8 and is checked with [ruff](https://docs.astral.sh/ruff/):

```bash
uv run ruff check .
```
