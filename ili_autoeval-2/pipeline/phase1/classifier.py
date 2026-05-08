"""
pipeline/phase1/classifier.py — Random Forest component type classifier.
Trains on pseudo-label corrected data and predicts disagreements.
"""

from __future__ import annotations

import pathlib
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import MODELS_DIR, PIPE_EQUIVALENT_TYPES, BEND_EQUIVALENT_TYPES, EXCLUDE_FROM_PHASE2

_MODEL_PATH = pathlib.Path(MODELS_DIR) / 'rf_phase1_classifier.pkl'
_ENCODER_PATH = pathlib.Path(MODELS_DIR) / 'rf_phase1_label_encoder.pkl'

_FEATURE_COLS = [
    'pipe_length_ft', 'MAG', 'WT_A_in', 'vel', 'LRC_in', 'rho',
    'is_cased', 'is_sleeved',
    'neighbor_MAG_mean', 'neighbor_length_mean',
    'component_class_encoded',
]


def _encode_component_class(types: pd.Series) -> pd.Series:
    def _cls(t: str) -> int:
        if t in PIPE_EQUIVALENT_TYPES:
            return 0
        if t in BEND_EQUIVALENT_TYPES:
            return 1
        return 2
    return types.map(_cls).astype(int)


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble feature matrix from pipeline DataFrame."""
    feat = pd.DataFrame(index=df.index)
    feat['pipe_length_ft'] = pd.to_numeric(df.get('pipe_length_ft', df.get('pipe length', 0)), errors='coerce').fillna(0)
    feat['MAG'] = pd.to_numeric(df.get('MAG', 0), errors='coerce').fillna(0)
    feat['WT_A_in'] = pd.to_numeric(df.get('WT_A_in', df.get('WT_A', 0)), errors='coerce').fillna(0)
    feat['vel'] = pd.to_numeric(df.get('vel', 0), errors='coerce').fillna(0)
    feat['LRC_in'] = pd.to_numeric(df.get('LRC_in', df.get('LRC', 0)), errors='coerce').fillna(0)
    feat['rho'] = pd.to_numeric(df.get('rho', 180), errors='coerce').fillna(180)
    feat['is_cased'] = df.get('is_cased', 0).astype(int)
    feat['is_sleeved'] = df.get('is_sleeved', 0).astype(int)

    # Rolling neighbor context (window=5)
    feat['neighbor_MAG_mean'] = feat['MAG'].rolling(5, min_periods=1, center=True).mean()
    feat['neighbor_length_mean'] = feat['pipe_length_ft'].rolling(5, min_periods=1, center=True).mean()

    feat['component_class_encoded'] = _encode_component_class(df['Type'])

    return feat[_FEATURE_COLS]


def train_component_classifier(df: pd.DataFrame) -> RandomForestClassifier:
    """
    Train Random Forest to predict component type.

    Features: pipe_length_ft, MAG, WT_A_in, vel, LRC_in, rho,
              is_cased, is_sleeved, neighbor_MAG_mean, neighbor_length_mean,
              component_class_encoded

    Pseudo-label corrections applied before training:
      R04 fired → 'PIPE'
      R02 fired → 'TEE'

    Uses 5-fold CV to generate out-of-fold probabilities for PR calibration.

    Args:
        df: pipeline DataFrame (must include rule_ids column from run_all_rules)

    Returns:
        Fitted RandomForestClassifier
    """
    # Pseudo-label correction
    labels = df['Type'].copy()
    if 'rule_ids' in df.columns:
        r02_mask = df['rule_ids'].str.contains('R02', na=False)
        r04_mask = df['rule_ids'].str.contains('R04', na=False)
        labels[r02_mask] = 'TEE'
        labels[r04_mask] = 'PIPE'

    X = _build_features(df)
    y = labels

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    clf.fit(X.values, y_enc)

    with open(_MODEL_PATH, 'wb') as fh:
        pickle.dump(clf, fh)
    with open(_ENCODER_PATH, 'wb') as fh:
        pickle.dump(le, fh)

    # 5-fold CV for pred probs (used by calibrate_classifier_threshold later)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(y_enc), len(le.classes_)))
    for train_idx, val_idx in skf.split(X.values, y_enc):
        cv_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        cv_clf.fit(X.values[train_idx], y_enc[train_idx])
        oof_probs[val_idx] = cv_clf.predict_proba(X.values[val_idx])

    oof_path = pathlib.Path(MODELS_DIR) / 'rf_phase1_oof_probs.pkl'
    with open(oof_path, 'wb') as fh:
        pickle.dump({'probs': oof_probs, 'labels': y_enc, 'classes': le.classes_}, fh)

    print(f"RF classifier saved → {_MODEL_PATH}")
    print(f"Classes: {list(le.classes_)}")

    return clf


def predict_component_types(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    Load saved RF classifier. Predict type and confidence per row.
    Flag disagreements where confidence > threshold.

    Args:
        df: pipeline DataFrame
        threshold: minimum confidence to flag classifier disagreement

    Returns:
        df with added columns: predicted_type, classifier_conf, classifier_disagrees
    """
    if not _MODEL_PATH.exists():
        raise FileNotFoundError(
            f"RF classifier model not found at {_MODEL_PATH}. "
            "Run: python train_phase2.py --input data/raw/sample_pipeline.csv"
        )
    with open(_MODEL_PATH, 'rb') as fh:
        clf = pickle.load(fh)
    with open(_ENCODER_PATH, 'rb') as fh:
        le = pickle.load(fh)

    X = _build_features(df)
    probs = clf.predict_proba(X.values)
    pred_idx = np.argmax(probs, axis=1)
    pred_types = le.inverse_transform(pred_idx)
    confidences = probs[np.arange(len(probs)), pred_idx]

    df = df.copy()
    df['predicted_type'] = pred_types
    df['classifier_conf'] = np.round(confidences, 4)
    df['classifier_disagrees'] = (
        (pred_types != df['Type'].values) & (confidences > threshold)
    ).astype(int)

    return df
