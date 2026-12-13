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

