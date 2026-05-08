"""
ILI-AutoEval configuration. All units are imperial.
"""

# ── Specification limits ─────────────────────────────────────────────
VELOCITY_MAX_FPS     = 9.8        # ft/s — above this is speed excursion
VELOCITY_MIN_FPS     = 0.3        # ft/s
LRC_MAX_IN           = 0.020      # inches — above this: lift-off out of spec (≈ 0.5 mm)
LRC_HIGH_IN          = 0.040      # inches — above this: WT_ID unreliable (≈ 1.0 mm)
BEND_RADIUS_MIN_D    = 20         # bends with radius > 20D classified as BEND component

# ── Wall thickness classes (inches) ──────────────────────────────────
# Common API 5L pipe WT values — adjust to match actual pipeline
WT_CLASSES_IN        = [0.250, 0.280, 0.315, 0.375, 0.500]
WT_SNAP_TOLERANCE_IN = 0.010      # snap WT_A to nearest class if within ±0.010"

# ── Feature engineering ───────────────────────────────────────────────
NEIGHBOR_WINDOW      = 5          # rolling window for neighbor context features

# ── Phase 2 model thresholds ─────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.65       # below this → human review queue
CLEANLAB_THRESHOLD   = 0.30       # below this → likely mislabeled WT_A
HMM_HIGH_CONF        = 0.80       # minimum confidence to use as emission model sample

# ── Component type grouping ───────────────────────────────────────────
PIPE_EQUIVALENT_TYPES   = ['PIPE', 'TAP', 'AGM']
BEND_EQUIVALENT_TYPES   = ['BEND']
EXCLUDE_FROM_PHASE2     = ['FLANGE', 'VALVE', 'TEE']

# ── Phase 1 thresholds (initial defaults — overwritten by calibrate.py) ─
# These are fallback values only. calibrate.py writes data/models/calibrated_thresholds.json
# which the rules engine loads at runtime. Do not rely on these for production.
JOINT_LENGTH_ANOMALY_IQR_MULT = 3.0    # Tukey far fence multiplier (see calibrate.py)
MAG_PIPE_SIGMA_MULT           = 2.5    # mu + k*sigma fallback if GMM fails
CLASSIFIER_CONF_THRESHOLD     = 0.70   # fallback if no PR calibration data

# ── API 5L SMYS (psi) ────────────────────────────────────────────────
API5L_GRADES_PSI = {
    'X42': 42000, 'X46': 46000, 'X52': 52000,
    'X56': 56000, 'X60': 60000, 'X65': 65000, 'X70': 70000
}

# ── CSV column names ─────────────────────────────────────────────────
COL_LOG_DIST  = 'Log Dist'         # feet
COL_TYPE      = 'Type'
COL_LENGTH    = 'pipe length'      # feet
COL_COMMENT   = 'Comment'
COL_WT_A      = 'WT_A'            # inches — assigned wall thickness
COL_WT_C      = 'WT_C'            # inches — calculated from MAG
COL_WT_ID     = 'WT_ID'           # inches — calculated from caliper arm
COL_CPT_TYPE  = 'Cpt Type'
COL_YS        = 'YS'              # psi — yield strength
COL_MAG       = 'MAG'             # kA/m — magnetization
COL_VEL       = 'vel'             # ft/s — tool velocity
COL_RHO       = 'rho'             # nΩ·m — electrical resistivity
COL_LRC       = 'LRC'             # inches — lift-off / caliper arm displacement

# ── Paths (absolute, relative to this config.py file) ─────────────────
# Using pathlib ensures correct separators on Windows and macOS alike.
# All other modules resolve paths from ROOT so the app works regardless
# of which directory the user launches from.
import pathlib as _pathlib
ROOT            = _pathlib.Path(__file__).parent.resolve()
DB_PATH         = str(ROOT / 'db'   / 'decisions.db')
MODELS_DIR      = str(ROOT / 'data' / 'models')
RAW_DIR         = str(ROOT / 'data' / 'raw')
OUTPUT_DIR      = str(ROOT / 'data' / 'output')
THRESHOLDS_FILE = str(ROOT / 'data' / 'models' / 'calibrated_thresholds.json')
