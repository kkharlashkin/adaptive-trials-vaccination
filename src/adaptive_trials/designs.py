import numpy as np
from scipy import stats
from scipy.integrate import trapezoid

from adaptive_trials.config import FLOOR_EXPONENT, K


def thompson_probabilities(vaccinated, not_vaccinated, grid_size=2_000):
    """Probability that each arm is the best one under its Beta posterior.

    Parameters
    ----------
    vaccinated, not_vaccinated : np.ndarray, shape (K,)
        Outcomes observed so far on each arm.
    grid_size : int
        Number of points used for the numerical integration.

    Returns
    -------
    np.ndarray, shape (K,)
        Thompson-sampling assignment probabilities; they sum to 1.
    """
    # Before any data, all posteriors are identical, so every arm is equally likely to be best.
    if vaccinated.sum() + not_vaccinated.sum() == 0:
        return np.full(K, 1 / K)

    alpha = 1 + vaccinated            # Beta posterior parameters with a Beta(1, 1) prior
    beta = 1 + not_vaccinated

    # Grid of possible vaccination rates covering all three posteriors.
    lowest = stats.beta.ppf(1e-10, alpha, beta).min()
    highest = stats.beta.ppf(1 - 1e-10, alpha, beta).max()
    x = np.linspace(lowest, highest, grid_size)

    density = stats.beta.pdf(x[:, None], alpha, beta)       # f_a(x): how likely each value is
    below = stats.beta.cdf(x[:, None], alpha, beta)         # F_a(x): chance the arm is below x

    probabilities = np.empty(K)
    for arm in range(K):
        others_below = np.prod(np.delete(below, arm, axis=1), axis=1)   # all other arms below x
        probabilities[arm] = trapezoid(density[:, arm] * others_below, x)

    probabilities = np.clip(probabilities, 0, None)          # remove tiny negative rounding errors
    return probabilities / probabilities.sum()


def design_rct(vaccinated, not_vaccinated, batch):
    """RCT: equal split in every batch. Returns K assignment probabilities."""
    return np.full(K, 1 / K)


def design_ts(vaccinated, not_vaccinated, batch):
    """Thompson sampling without a floor. Returns K assignment probabilities."""
    return thompson_probabilities(vaccinated, not_vaccinated)


def design_ts_floor(vaccinated, not_vaccinated, batch):
    """Thompson sampling with a decaying floor batch^(-0.7) / K.

    Returns K assignment probabilities, each at least as large as the floor.
    """
    floor = batch ** (-FLOOR_EXPONENT) / K
    return floor + (1 - K * floor) * thompson_probabilities(vaccinated, not_vaccinated)


DESIGNS = {"RCT": design_rct, "TS": design_ts, "TS + floor": design_ts_floor}
