from dataclasses import dataclass

import numpy as np
import pandas as pd

from adaptive_trials.config import N_BATCHES, SAMPLE_SIZES, TRUE_RATES, K
from adaptive_trials.designs import DESIGNS
from adaptive_trials.metrics import experiment_regret


@dataclass
class Trial:
    """One simulated trial, stored as three tables (rows = batches, columns = arms).

    Attributes
    ----------
    e : np.ndarray, shape (n_batches, K)
        Assignment probability of each arm in each batch.
    n : np.ndarray, shape (n_batches, K)
        Number of participants assigned to each arm in each batch.
    s : np.ndarray, shape (n_batches, K)
        Number of vaccinated participants per arm in each batch.
    """

    e: np.ndarray
    n: np.ndarray
    s: np.ndarray

def batch_sizes(n_total, n_batches):
    """Split n_total participants into n_batches batches of (almost) equal size.

    Parameters
    ----------
    n_total : int
        Total number of participants.
    n_batches : int
        Number of batches.

    Returns
    -------
    np.ndarray of int, shape (n_batches,)
        Batch sizes; they add up to n_total.
    """
    boundaries = np.round(np.linspace(0, n_total, n_batches + 1)).astype(int)
    return np.diff(boundaries)

def simulate_trial(design, n_total, n_batches, rng):
    """Simulate one trial in which a design assigns participants batch by batch.

    Parameters
    ----------
    design : callable
        Function (vaccinated_so_far, not_vaccinated_so_far, batch_number) -> assignment
        probabilities, one per arm. It only sees outcomes from earlier batches.
    n_total : int
        Total number of participants.
    n_batches : int
        Number of batches.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    Trial
        Assignment probabilities, assignments and outcomes for every batch.
    """
    e = np.zeros((n_batches, K))
    n = np.zeros((n_batches, K), dtype=int)
    s = np.zeros((n_batches, K), dtype=int)

    vaccinated_so_far = np.zeros(K)       # running totals per arm, used by the design
    not_vaccinated_so_far = np.zeros(K)

    for b, batch_size in enumerate(batch_sizes(n_total, n_batches)):
        # 1. The design chooses this batch's probabilities from earlier outcomes only.
        e[b] = design(vaccinated_so_far, not_vaccinated_so_far, b + 1)
        # 2. Split the batch across arms with those probabilities.
        n[b] = rng.multinomial(batch_size, e[b])
        # 3. Draw how many participants on each arm get vaccinated.
        s[b] = rng.binomial(n[b], TRUE_RATES)
        # 4. Update the running totals that the design will see before the next batch.
        vaccinated_so_far += s[b]
        not_vaccinated_so_far += n[b] - s[b]

    return Trial(e=e, n=n, s=s)

def run_trials(n_sim, seed):
    """Simulate n_sim trials for every sample size and every design.

    Parameters
    ----------
    n_sim : int
        Number of replications.
    seed : int
        Master seed.

    Returns
    -------
    list of dict
        One entry per trial: sample size label, design, replication number,
        the Trial itself and its experiment regret.
    """
    records = []
    for sample_label, n_total in SAMPLE_SIZES.items():
        for rep in range(n_sim):
            for design_name, design in DESIGNS.items():
                # Same random stream for every design within a replication.
                rng = np.random.default_rng([seed, n_total, rep])
                trial = simulate_trial(design, n_total, N_BATCHES, rng)
                records.append({
                    "sample": sample_label,
                    "design": design_name,
                    "rep": rep,
                    "trial": trial,
                    "regret": experiment_regret(trial),
                })
    return records

def apply_estimator(trials, name, estimator):
    """Apply one estimator to every simulated trial.

    Parameters
    ----------
    trials : list of dict
        Output of run_trials(): one entry per simulated trial.
    name : str
        Estimator label used in tables and figures.
    estimator : callable
        Function Trial -> (estimate, standard error).

    Returns
    -------
    pd.DataFrame
        One row per trial: sample, design, rep, estimator, estimate, se.
    """
    rows = []
    for record in trials:
        estimate, se = estimator(record["trial"])
        rows.append({"sample": record["sample"], "design": record["design"],
                     "rep": record["rep"], "estimator": name,
                     "estimate": estimate, "se": se})
    return pd.DataFrame(rows)
