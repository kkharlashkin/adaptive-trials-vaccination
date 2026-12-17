import numpy as np

from adaptive_trials.config import CHATBOT, ONE_WAY, K


def estimate_dm(trial):
    """Difference in sample means (chatbot minus one-way) with the textbook standard error.

    Parameters
    ----------
    trial : Trial

    Returns
    -------
    tuple of float
        (estimate, standard error).
    """
    participants = trial.n.sum(axis=0)                  # N_a: participants per arm
    rates = trial.s.sum(axis=0) / participants          # Ȳ_a: observed vaccination rate per arm
    estimate = rates[CHATBOT] - rates[ONE_WAY]
    se = np.sqrt(rates[CHATBOT] * (1 - rates[CHATBOT]) / participants[CHATBOT]
                 + rates[ONE_WAY] * (1 - rates[ONE_WAY]) / participants[ONE_WAY])
    return estimate, se

# The six kinds of participant within a batch, in a fixed order:
# (assigned arm, vaccinated?) = (0, no), (0, yes), (1, no), (1, yes), (2, no), (2, yes)
KIND_ARM = np.repeat(np.arange(K), 2)          # assigned arm of each kind: [0, 0, 1, 1, 2, 2]
KIND_VACCINATED = np.tile([0.0, 1.0], K)       # outcome of each kind:      [0, 1, 0, 1, 0, 1]


def kind_counts(trial):
    """Number of participants of each kind in each batch.

    Parameters
    ----------
    trial : Trial

    Returns
    -------
    np.ndarray, shape (n_batches, 6)
        Counts in the order of KIND_ARM and KIND_VACCINATED.
    """
    counts = np.empty((trial.n.shape[0], 2 * K))
    counts[:, 0::2] = trial.n - trial.s       # not vaccinated, for arms 0, 1, 2
    counts[:, 1::2] = trial.s                 # vaccinated, for arms 0, 1, 2
    return counts

def scores(trial, arm, prediction):
    """Score Γ(arm) for each kind of participant in each batch.

    Parameters
    ----------
    trial : Trial
    arm : int
        Arm whose mean is being estimated.
    prediction : np.ndarray, shape (n_batches, K)
        Predicted arm means m_b(a); all zeros gives IPW.

    Returns
    -------
    np.ndarray, shape (n_batches, 6)
        One score per batch and kind of participant.
    """
    m = prediction[:, arm][:, None]           # prediction for this arm, one per batch
    e = trial.e[:, arm][:, None]              # assignment probability for this arm, one per batch
    received_arm = (KIND_ARM == arm)[None, :] # which kinds actually received this arm

    # Avoid dividing by zero. A probability of exactly 0 means nobody received the arm,
    # so the correction term below is never used for those cells.
    safe_e = np.where(e > 0, e, 1.0)
    correction = (KIND_VACCINATED[None, :] - m) / safe_e

    # Everyone gets the prediction; only those who received the arm get the correction.
    return m + np.where(received_arm, correction, 0.0)

def equal_weight_estimate(trial, prediction):
    """Average score difference (chatbot minus one-way) with the naive standard error.

    Parameters
    ----------
    trial : Trial
    prediction : np.ndarray, shape (n_batches, K)

    Returns
    -------
    tuple of float
        (estimate, standard error).
    """
    counts = kind_counts(trial)
    difference = scores(trial, CHATBOT, prediction) - scores(trial, ONE_WAY, prediction)
    n_total = counts.sum()

    estimate = (counts * difference).sum() / n_total              # average of D_i
    variance = (counts * (difference - estimate) ** 2).sum() / n_total ** 2
    return estimate, np.sqrt(variance)


def estimate_ipw(trial):
    """IPW estimate of θ using the known assignment probabilities. Returns (estimate, se)."""
    no_prediction = np.zeros_like(trial.e)
    return equal_weight_estimate(trial, no_prediction)

def prediction_from_earlier_batches(trial):
    """Each arm's vaccination rate in all earlier batches (zero before any data).

    Parameters
    ----------
    trial : Trial

    Returns
    -------
    np.ndarray, shape (n_batches, K)
        Row b holds the rates from batches 1, ..., b-1.
    """
    # Running totals up to and including each batch...
    cumulative_n = np.cumsum(trial.n, axis=0)
    cumulative_s = np.cumsum(trial.s, axis=0)
    # ...shifted down one row, so row b only contains batches before b.
    earlier_n = np.vstack([np.zeros(K), cumulative_n[:-1]])
    earlier_s = np.vstack([np.zeros(K), cumulative_s[:-1]])
    return np.divide(earlier_s, earlier_n, out=np.zeros((trial.n.shape[0], K)),
                     where=earlier_n > 0)

def estimate_aipw(trial):
    """AIPW estimate of θ with predictions from earlier batches. Returns (estimate, se)."""
    return equal_weight_estimate(trial, prediction_from_earlier_batches(trial))

def adaptively_weighted_mean(trial, arm, prediction):
    """Adaptively weighted AIPW estimate of one arm's mean, and its variance.

    Parameters
    ----------
    trial : Trial
    arm : int
        Arm whose mean is being estimated.
    prediction : np.ndarray, shape (n_batches, K)
        Predicted arm means from earlier batches.

    Returns
    -------
    tuple of float
        (estimate, variance).
    """
    counts = kind_counts(trial)
    arm_scores = scores(trial, arm, prediction)

    # One weight per batch, the same for everyone in that batch: h_b(a) = sqrt(e_b(a)).
    weight = np.sqrt(trial.e[:, arm])[:, None]

    total_weight = (weight * counts).sum()
    estimate = (weight * counts * arm_scores).sum() / total_weight
    variance = (weight ** 2 * counts * (arm_scores - estimate) ** 2).sum() / total_weight ** 2
    return estimate, variance

def estimate_aw_aipw(trial):
    """Adaptively weighted AIPW estimate of θ (separate weights per arm).

    Returns (estimate, se).
    """
    prediction = prediction_from_earlier_batches(trial)
    mean_chatbot, var_chatbot = adaptively_weighted_mean(trial, CHATBOT, prediction)
    mean_one_way, var_one_way = adaptively_weighted_mean(trial, ONE_WAY, prediction)
    return mean_chatbot - mean_one_way, np.sqrt(var_chatbot + var_one_way)

ESTIMATORS = {
    "Difference in means": estimate_dm,
    "IPW": estimate_ipw,
    "AIPW": estimate_aipw,
    "AW-AIPW": estimate_aw_aipw,
}
ESTIMATOR_ORDER = list(ESTIMATORS)
