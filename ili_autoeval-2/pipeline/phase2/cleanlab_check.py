"""
pipeline/phase2/cleanlab_check.py — Noisy label detection for WT_A assignments.
Uses Cleanlab find_label_issues with XGBoost out-of-fold probabilities.
"""

from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import WT_CLASSES_IN, CLEANLAB_THRESHOLD


def _encode_wt(wt_a: float) -> int:
    """Encode WT_A value as integer index into WT_CLASSES_IN."""
    for i, cls in enumerate(WT_CLASSES_IN):
        if abs(wt_a - cls) <= 0.005:
            return i
    # snap to nearest
    return int(np.argmin([abs(wt_a - c) for c in WT_CLASSES_IN]))


def run_cleanlab(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Detect likely mislabeled WT_A values using Cleanlab.

    Uses 5-fold stratified CV with XGBoost to generate out-of-fold pred_probs,
    then runs find_label_issues on the encoded WT class labels.

    Args:
        feature_matrix: feature DataFrame from build_feature_matrix(),
                        must include 'WT_A_in' column

    Returns:
        feature_matrix with added 'cleanlab_confidence' column (float 0–1,
        lower = more likely mislabeled)
    """
    from xgboost import XGBClassifier
    from sklearn.model_selection import StratifiedKFold
    from cleanlab.filter import find_label_issues

    df = feature_matrix.copy()

    feature_cols = [
        'component_class_encoded', 'MAG_corr', 'WT_C_in', 'WT_ID_corr_in',
        'YS_psi', 'joint_length_ft', 'vel_fps', 'LRC_in', 'rho',
        'delta_WT_C', 'delta_WT_ID', 'delta_MAG',
        'velocity_excursion', 'lrc_excursion', 'lrc_high',
        'mag_unreliable', 'is_cased', 'is_sleeved', 'WT_ID_missing', 'YS_missing',
        'neighbor_MAG_mean', 'neighbor_MAG_std', 'neighbor_WT_C_mean',
        'neighbor_WT_ID_mean', 'neighbor_WT_A_mode', 'neighbor_YS_mean',
        'YS_zscore', 'YS_modified_zscore',
    ]
    available_cols = [c for c in feature_cols if c in df.columns]

    X = df[available_cols].fillna(0).values
    y = np.array([_encode_wt(w) for w in df['WT_A_in'].values])
    n_classes = len(WT_CLASSES_IN)

    # 5-fold stratified CV for OOF probabilities
    oof_probs = np.zeros((len(y), n_classes))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    present_classes = np.unique(y)
    if len(present_classes) < 2:
        df['cleanlab_confidence'] = 1.0
        return df

    for train_idx, val_idx in skf.split(X, y):
        clf = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
            eval_metric='mlogloss',
            verbosity=0,
            use_label_encoder=False,
            num_class=n_classes if n_classes > 2 else None,
            objective='multi:softprob' if n_classes > 2 else 'binary:logistic',
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf.fit(X[train_idx], y[train_idx])
            proba = clf.predict_proba(X[val_idx])

        # Ensure proba has n_classes columns
        if proba.shape[1] < n_classes:
            full_proba = np.zeros((len(val_idx), n_classes))
            for j, cls in enumerate(clf.classes_):
                full_proba[:, int(cls)] = proba[:, j]
            proba = full_proba

        oof_probs[val_idx] = proba

    # Clip probs to avoid log(0)
    oof_probs = np.clip(oof_probs, 1e-6, 1.0)
    oof_probs = oof_probs / oof_probs.sum(axis=1, keepdims=True)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            issue_indices = find_label_issues(
                labels=y,
                pred_probs=oof_probs,
                return_indices_ranked_by='self_confidence',
            )

        # Build confidence scores: self-confidence = p(assigned class)
        self_conf = oof_probs[np.arange(len(y)), y]
        df['cleanlab_confidence'] = np.round(self_conf, 4)

    except Exception as exc:
        print(f"Cleanlab warning: {exc}. Setting all confidences to 1.0.")
        df['cleanlab_confidence'] = 1.0

    return df
