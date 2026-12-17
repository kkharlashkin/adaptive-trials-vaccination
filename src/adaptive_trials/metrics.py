import numpy as np
import pandas as pd

from adaptive_trials.config import GAPS, THETA, Z


def experiment_regret(trial):
    """Expected vaccinations lost compared with assigning everyone the best arm.

    Parameters
    ----------
    trial : Trial

    Returns
    -------
    float
        Sum over arms of (gap to the best arm) × (participants on that arm).
    """
    participants_per_arm = trial.n.sum(axis=0)
    return float((GAPS * participants_per_arm).sum())

def performance(estimates, standard_errors):
    """Bias, RMSE, coverage and CI width over replications, each with its MCSE.

    Parameters
    ----------
    estimates : pd.Series
        θ̂ from each replication.
    standard_errors : pd.Series
        Estimated standard error from each replication.

    Returns
    -------
    pd.Series
        Performance measures; bias, RMSE and width in percentage points.
    """
    n_sim = len(estimates)
    errors = estimates - THETA                     # how far each estimate is from the truth
    squared_errors = errors ** 2

    mse = squared_errors.mean()
    rmse = np.sqrt(mse)
    mse_mcse = np.sqrt(((squared_errors - mse) ** 2).sum() / (n_sim * (n_sim - 1)))

    covered = (errors.abs() <= Z * standard_errors)   # does the 95% interval contain θ?
    coverage = covered.mean()
    widths = 2 * Z * standard_errors

    return pd.Series({
        "bias": errors.mean() * 100,
        "bias_mcse": estimates.std(ddof=1) / np.sqrt(n_sim) * 100,
        "rmse": rmse * 100,
        "rmse_mcse": mse_mcse / (2 * rmse) * 100,     # delta method: MCSE(MSE) / (2 RMSE)
        "coverage": coverage,
        "coverage_mcse": np.sqrt(coverage * (1 - coverage) / n_sim),
        "width": widths.mean() * 100,
        "width_mcse": widths.std(ddof=1) / np.sqrt(n_sim) * 100,
    })


def summarise(results):
    """Apply performance() to every combination of sample size, design and estimator.

    Parameters
    ----------
    results : pd.DataFrame
        One row per replication with columns sample, design, estimator, estimate, se.

    Returns
    -------
    pd.DataFrame
        One row per (sample, design, estimator).
    """
    groups = results.groupby(["sample", "design", "estimator"], sort=False)[["estimate", "se"]]
    return groups.apply(lambda g: performance(g["estimate"], g["se"])).reset_index()

def regret_table(trials):
    """One row per trial with its experiment regret (the Trial object itself is left out).

    Parameters
    ----------
    trials : list of dict
        Output of run_trials().

    Returns
    -------
    pd.DataFrame
        Columns sample, design, rep, regret.
    """
    rows = []
    for record in trials:
        rows.append({"sample": record["sample"], "design": record["design"],
                     "rep": record["rep"], "regret": record["regret"]})
    return pd.DataFrame(rows)


def summarise_regret(regret):
    """Mean experiment regret per sample size and design, with its Monte Carlo standard error.

    Parameters
    ----------
    regret : pd.DataFrame
        Output of regret_table().

    Returns
    -------
    pd.DataFrame
        Columns mean and mcse, indexed by (sample, design).
    """
    groups = regret.groupby(["sample", "design"], sort=False)["regret"]
    return groups.agg(mean="mean", mcse=lambda x: x.std(ddof=1) / np.sqrt(len(x)))


KEYS = ["sample", "design"]


def estimator_columns(summary, estimator, prefix):
    """Coverage, CI width and a 'coverage not detectably below 95%' flag for one estimator."""
    part = summary[summary["estimator"] == estimator].set_index(KEYS)
    return pd.DataFrame({
        f"{prefix}_coverage": part["coverage"],
        f"{prefix}_width": part["width"],
        f"{prefix}_valid": part["coverage"] >= 0.95 - 2 * part["coverage_mcse"],
    })


def price_list(regret_summary, summary):
    """Table 1: regret next to coverage and CI width for difference in means and AW-AIPW.

    Parameters
    ----------
    regret_summary : pd.DataFrame
        Output of summarise_regret().
    summary : pd.DataFrame
        Output of summarise().

    Returns
    -------
    pd.DataFrame
        One row per (sample, design).
    """
    table = pd.concat([
        regret_summary.rename(columns={"mean": "regret", "mcse": "regret_mcse"}),
        estimator_columns(summary, "Difference in means", "dm"),
        estimator_columns(summary, "AW-AIPW", "aw"),
    ], axis=1)
    return table.reset_index()
