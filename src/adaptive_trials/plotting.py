import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from adaptive_trials.config import ARMS, K, CONTROL, ONE_WAY, CHATBOT, N_BATCHES, SAMPLE_SIZES, Z
from adaptive_trials.designs import DESIGNS
from adaptive_trials.estimators import ESTIMATOR_ORDER
from adaptive_trials.simulate import simulate_trial

def set_style():
    """Black-and-white chart style, readable in print."""
    plt.rcParams.update({
        "figure.dpi": 110,
            "font.size": 11,             # large enough to stay readable when scaled to 80% page width
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "black",
            "axes.grid": True,
            "axes.grid.axis": "y",       # horizontal grid lines only
            "grid.color": "0.88",        # very light grey
            "grid.linewidth": 0.6,
    })

ARM_LINES = {CONTROL: ":", ONE_WAY: "--", CHATBOT: "-"}      # line style identifies the arm
ARM_MARKERS = {CONTROL: "o", ONE_WAY: "s", CHATBOT: "^"}

def plot_assignment_paths(seed, n_total=25_000):
    """Assignment probabilities by batch in one simulated trial, one panel per design.

    Parameters
    ----------
    seed : int
        Master seed; the trial uses the stream [seed, n_total, 0].
    n_total : int
        Trial size (default: the pilot).

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    batches = np.arange(1, N_BATCHES + 1)
    for ax, (name, design) in zip(axes, DESIGNS.items()):
        trial = simulate_trial(design, n_total, N_BATCHES, np.random.default_rng([seed, n_total, 0]))
        for arm in range(K):
            ax.plot(batches, trial.e[:, arm], ls=ARM_LINES[arm], marker=ARM_MARKERS[arm],
                    color="black", mfc="white", lw=1.5, label=ARMS[arm])
        ax.set_title(name, loc="left")
        ax.set_xlabel("batch")
        ax.set_xticks(batches)
    axes[0].set_ylabel("assignment probability")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    return fig

DESIGN_STYLE = {   # black-and-white encoding: shape and fill identify the design
    "RCT": {"marker": "o", "mfc": "white", "mec": "black"},
    "TS": {"marker": "s", "mfc": "black", "mec": "black"},
    "TS + floor": {"marker": "^", "mfc": "0.6", "mec": "black"},
}
BIAS_LIMITS = (-0.1, 0.25)          # visible range of the bias axis (pp)
COVERAGE_LIMITS = (0.5, 1.0)        # visible range of the coverage axis


def draw_point(ax, x, value, error, limits, style):
    """Draw one estimate with its error bar, or an arrow if it lies outside the axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    x : float
        Horizontal position.
    value, error : float
        Point value and half-width of its error bar (1.96 × MCSE).
    limits : tuple of float
        Visible (lower, upper) range of the axis.
    style : dict
        Marker style for the design.
    """
    lower, upper = limits
    if lower <= value <= upper:
        ax.errorbar(x, value, yerr=error, fmt="none", ecolor="black", elinewidth=1.2,
                    capsize=3, capthick=1.2, zorder=2)
        ax.plot(x, value, ms=6, ls="none", zorder=3, **style)
        return
    # Off-scale: put the marker on the edge of the panel and write the true value next to it,
    # with an arrow showing the direction in which the point lies outside the axis.
    edge, arrow = (upper, "↑") if value > upper else (lower, "↓")
    ax.plot(x, edge, ms=6, ls="none", zorder=3, clip_on=False, **style)
    ax.text(x + 0.08, edge, f"{arrow} {value:.2f}", fontsize=9, va="center", ha="left")


def plot_bias_coverage(summary, n_sim):
    """Two-by-two figure: bias (top) and coverage (bottom) by estimator, design and sample size.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of summarise().
    n_sim : int
        Number of replications; sets the width of the grey band around 95%.

    Returns
    -------
    matplotlib.figure.Figure
    """
    coverage_band = 2 * np.sqrt(0.95 * 0.05 / n_sim)   # ±2 MCSE around 0.95

    samples = list(SAMPLE_SIZES)
    offsets = dict(zip(DESIGNS, [-0.25, 0.0, 0.25]))     # spread the three designs apart
    rows = [   # (summary column, target value, axis label, visible range)
        ("bias", 0.0, "Bias (pp)", BIAS_LIMITS),
        ("coverage", 0.95, "Coverage of 95% CI", COVERAGE_LIMITS),
    ]

    fig, axes = plt.subplots(2, len(samples), figsize=(8, 4.6), sharex=True)
    for col, sample in enumerate(samples):
        for row, (measure, target, label, limits) in enumerate(rows):
            ax = axes[row, col]
            if measure == "coverage":
                ax.axhspan(target - coverage_band, target + coverage_band, color="0.85", lw=0)
            ax.axhline(target, color="black", lw=0.8, ls="--", zorder=1)

            for design in DESIGNS:
                part = (summary[(summary["sample"] == sample) & (summary["design"] == design)]
                        .set_index("estimator").loc[ESTIMATOR_ORDER])
                for i, estimator in enumerate(ESTIMATOR_ORDER):
                    draw_point(ax, i + offsets[design], part.loc[estimator, measure],
                               Z * part.loc[estimator, f"{measure}_mcse"], limits,
                               DESIGN_STYLE[design])

            ax.set_ylim(limits)
            ax.set_ylabel(label if col == 0 else "")
            if row == 0:
                ax.set_title(sample, loc="left")
            # Light vertical separators between estimator groups.
            for boundary in np.arange(0.5, len(ESTIMATOR_ORDER) - 1, 1.0):
                ax.axvline(boundary, color="0.88", lw=0.6, zorder=0)

    tick_labels = ["Difference\nin means", "IPW", "AIPW", "AW-AIPW"]
    for ax in axes[1]:
        ax.set_xticks(np.arange(len(ESTIMATOR_ORDER)), tick_labels)
        ax.set_xlim(-0.5, len(ESTIMATOR_ORDER) - 0.5)

    # Legend: designs, then what the bars, lines and band mean.
    handles = [Line2D([], [], ls="none", ms=6, label=name, **style)
               for name, style in DESIGN_STYLE.items()]
    handles += [
        Line2D([], [], color="black", lw=1.2, marker="_", ms=8, label="±1.96 MCSE"),
        Line2D([], [], color="black", lw=0.8, ls="--", label="target"),
        Patch(facecolor="0.85", label="95% ± 2 MCSE"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    return fig