"""
pipeline/phase1/calibrate.py — Derives Phase 1 rule thresholds from data.
No hardcoded multipliers. Saves to data/models/calibrated_thresholds.json.
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import warnings
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import (
    PIPE_EQUIVALENT_TYPES, WT_CLASSES_IN, THRESHOLDS_FILE,
    JOINT_LENGTH_ANOMALY_IQR_MULT, MAG_PIPE_SIGMA_MULT,
    CLASSIFIER_CONF_THRESHOLD,
)

logger = logging.getLogger(__name__)
_THRESHOLDS_PATH = pathlib.Path(THRESHOLDS_FILE)


def calibrate_joint_length_threshold(df: pd.DataFrame) -> dict:
    """
    Derive anomalous joint length threshold per WT class using Tukey's far fence.

    Method (Tukey 1977, Exploratory Data Analysis):
      For each (component_class='PIPE', WT_A) group:
        Q1, Q3 = 25th/75th percentile of pipe_length_ft
        IQR = Q3 - Q1
        upper_fence = Q3 + 3.0 * IQR  (far fence — flags only extreme outliers)

    Minimum group size: 10. If fewer, use global PIPE population fence.

    Returns:
        dict keyed by 'PIPE_{wt_a}': upper_fence_ft
    """
    pipe_df = df[df['component_class'] == 'PIPE'].copy()
    results: dict[str, float] = {}
    notes: dict[str, str] = {}

    # Global fallback fence
    if len(pipe_df) >= 10:
        gq1 = pipe_df['pipe_length_ft'].quantile(0.25)
        gq3 = pipe_df['pipe_length_ft'].quantile(0.75)
        g_iqr = gq3 - gq1
        global_fence = gq3 + JOINT_LENGTH_ANOMALY_IQR_MULT * g_iqr
    else:
        global_fence = 60.0  # hard fallback

    for wt_val in WT_CLASSES_IN:
        key = f'PIPE_{wt_val}'
        group = pipe_df[np.isclose(pipe_df['WT_A_in'], wt_val, atol=0.001)]['pipe_length_ft']
        if len(group) >= 10:
            q1 = group.quantile(0.25)
            q3 = group.quantile(0.75)
            iqr = q3 - q1
            fence = q3 + JOINT_LENGTH_ANOMALY_IQR_MULT * iqr
            results[key] = round(float(fence), 2)
            notes[key] = f'Tukey far fence 3.0×IQR (n={len(group)})'
        else:
            results[key] = round(float(global_fence), 2)
            notes[key] = f'Global PIPE fence (group n={len(group)} < 10)'

    return results, notes


def _gmm_boundary(mu1: float, sigma1: float, w1: float,
                  mu2: float, sigma2: float, w2: float) -> float | None:
    """
    Analytical decision boundary between two 1D Gaussians.
    Solves w1*N(x;mu1,s1) = w2*N(x;mu2,s2) → quadratic in x.
    Returns root between mu1 and mu2, or None if not found.
    """
    if abs(sigma1 - sigma2) < 1e-10:
        # Equal variances: simple midpoint weighted by log odds
        return (mu1 + mu2) / 2 + sigma1 ** 2 * np.log(w2 / w1) / (mu2 - mu1)

    a = 1.0 / (2 * sigma2 ** 2) - 1.0 / (2 * sigma1 ** 2)
    b = mu1 / (sigma1 ** 2) - mu2 / (sigma2 ** 2)
    c = (
        mu2 ** 2 / (2 * sigma2 ** 2)
        - mu1 ** 2 / (2 * sigma1 ** 2)
        + np.log(sigma1 / sigma2)
        + np.log(w2 / w1)
    )

    discriminant = b ** 2 - 4 * a * c
    if discriminant < 0:
        return None

    lo = min(mu1, mu2)
    hi = max(mu1, mu2)
    for root in [(-b + np.sqrt(discriminant)) / (2 * a),
                 (-b - np.sqrt(discriminant)) / (2 * a)]:
        if lo <= root <= hi:
            return float(root)
    return None


def calibrate_mag_tee_threshold(df: pd.DataFrame) -> tuple[dict, dict]:
    """
    Derive MAG threshold for tee/high-component detection per WT class
    using GMM (2 components) on PIPE-equivalent rows.

    Falls back to mu + 2.5*sigma if GMM not well-separated.

    Returns:
        (thresholds dict keyed by str(wt_a), notes dict)
    """
    pipe_df = df[df['Type'].isin(PIPE_EQUIVALENT_TYPES)].copy()
    results: dict[str, float] = {}
    notes: dict[str, str] = {}

    for wt_val in WT_CLASSES_IN:
        key = str(wt_val)
        group = pipe_df[np.isclose(pipe_df['WT_A_in'], wt_val, atol=0.001)]['MAG']
        if len(group) < 10:
            results[key] = round(float(group.mean() + MAG_PIPE_SIGMA_MULT * group.std()), 2)
            notes[key] = f'mu+2.5sigma fallback (n={len(group)} < 10)'
            continue

        mag_vals = group.values.reshape(-1, 1)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                gmm = GaussianMixture(n_components=2, random_state=42, max_iter=200)
                gmm.fit(mag_vals)

            means = gmm.means_.flatten()
            stds = np.sqrt(gmm.covariances_.flatten())
            weights = gmm.weights_

            idx_low = int(np.argmin(means))
            idx_high = int(np.argmax(means))
            mu1, s1, w1 = means[idx_low], stds[idx_low], weights[idx_low]
            mu2, s2, w2 = means[idx_high], stds[idx_high], weights[idx_high]

            well_separated = abs(mu2 - mu1) >= 2 * (s1 + s2)
            if well_separated:
                boundary = _gmm_boundary(mu1, s1, w1, mu2, s2, w2)
                if boundary is not None:
                    results[key] = round(float(boundary), 2)
                    notes[key] = f'GMM 2-component boundary (n={len(group)})'
                    continue

            # Fallback: mu + k*sigma of lower component
            threshold = mu1 + MAG_PIPE_SIGMA_MULT * s1
            results[key] = round(float(threshold), 2)
            notes[key] = f'mu+2.5sigma fallback — GMM not well-separated (n={len(group)})'

        except Exception as exc:
            threshold = float(group.mean() + MAG_PIPE_SIGMA_MULT * group.std())
            results[key] = round(threshold, 2)
            notes[key] = f'mu+2.5sigma fallback — GMM error: {exc}'

    return results, notes


def calibrate_classifier_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    target_precision: float = 0.90,
) -> float:
    """
    Derive RF disagreement confidence threshold via precision-recall curve.

    Args:
        y_true: 1 if component type was genuinely wrong, 0 otherwise
        y_pred_proba: classifier probability for the disagreeing class
        target_precision: minimum acceptable precision (default 0.90)

    Returns:
        float threshold
    """
    if len(y_true) < 30:
        logger.warning(
            "Insufficient labeled data for PR calibration. "
            "Using default threshold 0.70. Recalibrate after 30+ decisions."
        )
        return CLASSIFIER_CONF_THRESHOLD

    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    # thresholds has len = len(precision) - 1
    for p, t in zip(precision[:-1], thresholds):
        if p >= target_precision:
            return float(t)

    return CLASSIFIER_CONF_THRESHOLD


def run_all_calibrations(df: pd.DataFrame) -> dict:
    """
    Master calibration function. Runs all calibrations and saves to JSON.

    Args:
        df: raw pipeline DataFrame with component_class and WT_A_in columns

    Returns:
        dict of calibrated thresholds
    """
    print("\n── Phase 1 Calibration ──────────────────────────────────────")

    jl_thresholds, jl_notes = calibrate_joint_length_threshold(df)
    mag_thresholds, mag_notes = calibrate_mag_tee_threshold(df)

    print(f"Joint length upper fences (ft):")
    for k, v in jl_thresholds.items():
        print(f"  {k}: {v:.2f} ft  [{jl_notes[k]}]")

    print(f"\nMAG tee detection thresholds (kA/m):")
    for k, v in mag_thresholds.items():
        print(f"  WT {k} in: {v:.2f} kA/m  [{mag_notes[k]}]")

    print(f"\nClassifier threshold: using default {CLASSIFIER_CONF_THRESHOLD} "
          "(no labeled decisions yet — recalibrate after 30+ decisions)")

    combined_notes = {}
    for k, v in jl_notes.items():
        combined_notes[f'joint_length_{k}'] = v
    for k, v in mag_notes.items():
        combined_notes[f'mag_threshold_{k}'] = v

    thresholds = {
        'joint_length_upper_fence_ft': jl_thresholds,
        'mag_tee_threshold_kam': mag_thresholds,
        'classifier_conf_threshold': CLASSIFIER_CONF_THRESHOLD,
        'calibrated_at': datetime.now().isoformat(timespec='seconds'),
        'calibration_notes': combined_notes,
    }

    _THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_THRESHOLDS_PATH, 'w') as fh:
        json.dump(thresholds, fh, indent=2)

    print(f"\nThresholds saved → {_THRESHOLDS_PATH}")
    print("─" * 60)
    return thresholds


def load_thresholds() -> dict:
    """
    Load calibrated thresholds from JSON.
    Falls back to config defaults with a warning if file missing.
    """
    if not _THRESHOLDS_PATH.exists():
        logger.warning(
            f"Thresholds file not found at {_THRESHOLDS_PATH}. "
            "Using config defaults. Run train_phase2.py first."
        )
        return {
            'joint_length_upper_fence_ft': {
                f'PIPE_{wt}': 60.0 for wt in WT_CLASSES_IN
            },
            'mag_tee_threshold_kam': {
                str(wt): 30.0 for wt in WT_CLASSES_IN
            },
            'classifier_conf_threshold': CLASSIFIER_CONF_THRESHOLD,
        }

    with open(_THRESHOLDS_PATH) as fh:
        return json.load(fh)
