from pathlib import Path

import numpy as np
from scipy import stats

# ---- Folders (relative to the project root) -------------------------------
ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

# ---- How much to simulate -------------------------------------------------
QUICK_RUN = False                       # True = 200 replications, False = 2,000
N_SIM = 200 if QUICK_RUN else 2_000
SEED = 20261211

SAMPLE_SIZES = {
    "Full trial (N = 249,705)": 249_705,
    "Pilot (N = 25,000)": 25_000,
}
N_BATCHES = 10
FLOOR_EXPONENT = 0.7      # floor l_b = b^(-0.7) / 3, as in Hadad et al. (2021)
Z = stats.norm.ppf(0.975) # 1.96

# ---- The simulated world --------------------------------------------------
ARMS = ["Control", "One-way", "Chatbot"]
CONTROL, ONE_WAY, CHATBOT = 0, 1, 2
K = len(ARMS)

TRUE_RATES = np.array([0.0070, 0.0126, 0.0225])     # Brown, Barrera et al. (2024)
THETA = TRUE_RATES[CHATBOT] - TRUE_RATES[ONE_WAY]
GAPS = TRUE_RATES.max() - TRUE_RATES
