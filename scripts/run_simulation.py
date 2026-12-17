"""Run the full simulation study and save its outputs.

Writes results/results.csv, results/summary.csv, results/table1_price_list.csv
and figures/fig1_bias_coverage.pdf.
Set QUICK_RUN = True in src/adaptive_trials/config.py for a quick 200-replication test.
"""
import pandas as pd

from adaptive_trials.config import FIG_DIR, N_SIM, RESULTS_DIR, SEED
from adaptive_trials.estimators import ESTIMATORS
from adaptive_trials.metrics import price_list, regret_table, summarise, summarise_regret
from adaptive_trials.plotting import plot_bias_coverage, set_style
from adaptive_trials.simulate import apply_estimator, run_trials


def main():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Simulate every trial once.
    print(f"Simulating {N_SIM:,} replications per design and sample size ...")
    trials = run_trials(N_SIM, SEED)
    regret = regret_table(trials)

    # 2. Apply all four estimators to the same trials.
    tables = []
    for name, estimator in ESTIMATORS.items():
        tables.append(apply_estimator(trials, name, estimator))
    results = pd.concat(tables, ignore_index=True)
    results = results.merge(regret, on=["sample", "design", "rep"])
    summary = summarise(results)

    # 3. Save the tables.
    results.to_csv(RESULTS_DIR / "results.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    table1 = price_list(summarise_regret(regret), summary)
    table1.to_csv(RESULTS_DIR / "table1_price_list.csv", index=False)

    # 4. Save Figure 1.
    set_style()
    fig = plot_bias_coverage(summary, N_SIM)
    fig.savefig(FIG_DIR / "fig1_bias_coverage.pdf", bbox_inches="tight")
    print("Saved tables to results/ and Figure 1 to figures/")


if __name__ == "__main__":
    main()
