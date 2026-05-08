"""
pipeline/phase2/model.py — XGBoost + SHAP + rule-based explanation for WT assignment.
"""

from __future__ import annotations

import json
import pathlib
import pickle
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import (
    WT_CLASSES_IN, CONFIDENCE_THRESHOLD, VELOCITY_MAX_FPS,
    LRC_MAX_IN, LRC_HIGH_IN, NEIGHBOR_WINDOW, MODELS_DIR,
)

_MODELS_DIR = pathlib.Path(MODELS_DIR)

FEATURE_COLS = [
    'component_class_encoded', 'MAG_corr', 'WT_C_in', 'WT_ID_corr_in',
    'YS_psi', 'joint_length_ft', 'vel_fps', 'LRC_in', 'rho',
    'delta_WT_C', 'delta_WT_ID', 'delta_MAG',
    'velocity_excursion', 'lrc_excursion', 'lrc_high',
    'mag_unreliable', 'is_cased', 'is_sleeved', 'WT_ID_missing', 'YS_missing',
    'neighbor_MAG_mean', 'neighbor_MAG_std', 'neighbor_WT_C_mean',
    'neighbor_WT_ID_mean', 'neighbor_WT_A_mode', 'neighbor_YS_mean',
    'YS_zscore', 'YS_modified_zscore',
]


def _encode_wt(wt: float) -> int:
    for i, cls in enumerate(WT_CLASSES_IN):
        if abs(wt - cls) <= 0.005:
            return i
    return int(np.argmin([abs(wt - c) for c in WT_CLASSES_IN]))


def _decode_wt(idx: int) -> float:
    if 0 <= idx < len(WT_CLASSES_IN):
        return WT_CLASSES_IN[idx]
    return WT_CLASSES_IN[0]


def train_models(feature_matrix: pd.DataFrame) -> dict:
    """
    Train separate XGBoost classifiers for PIPE and BEND.

    Train/test split: last 30% of log_dist_ft is test set.
    WT class labels are indices into WT_CLASSES_IN.
    Prints confusion matrix, exact match accuracy, within-one-class accuracy.
    Saves: xgb_pipe.pkl, xgb_bend.pkl, shap_pipe.pkl, shap_bend.pkl

    Args:
        feature_matrix: output of build_feature_matrix()

    Returns:
        dict with 'PIPE' and 'BEND' fitted models
    """
    from xgboost import XGBClassifier
    import shap

    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models: dict[str, Any] = {}

    for cls, cls_types, pkl_name, shap_name in [
        ('PIPE', ['PIPE', 'TAP', 'AGM'], 'xgb_pipe.pkl', 'shap_pipe.pkl'),
        ('BEND', ['BEND'], 'xgb_bend.pkl', 'shap_bend.pkl'),
    ]:
        sub = feature_matrix[
            feature_matrix.get('component_class',
                                feature_matrix['Type'] if 'Type' in feature_matrix.columns
                                else pd.Series('PIPE', index=feature_matrix.index)
                                ).isin(cls_types)
        ].copy()

        if len(sub) < 10:
            print(f"Insufficient data for {cls} model ({len(sub)} rows). Skipping.")
            continue

        avail = [c for c in FEATURE_COLS if c in sub.columns]
        X = sub[avail].fillna(0).values
        y = np.array([_encode_wt(w) for w in sub['WT_A_in'].values])

        # Chainage split
        split_dist = sub['log_dist_ft'].quantile(0.70)
        train_mask = sub['log_dist_ft'] <= split_dist
        test_mask = ~train_mask

        X_train, y_train = X[train_mask.values], y[train_mask.values]
        X_test, y_test = X[test_mask.values], y[test_mask.values]

        # Use classes present in the FULL sub-dataset so train/test labels are consistent
        n_classes = len(np.unique(y))
        if n_classes < 2:
            n_classes = 2

        clf = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf.fit(X_train, y_train, verbose=False)

        # Test metrics
        if len(X_test) > 0:
            y_pred = clf.predict(X_test)
            exact_acc = float((y_pred == y_test).mean())
            within_one = float(np.mean(np.abs(y_pred - y_test) <= 1))
            print(f"\n── {cls} model (test set n={len(X_test)}) ──")
            print(f"  Exact match accuracy    : {exact_acc:.3f}")
            print(f"  Within-one-class acc    : {within_one:.3f}")

            # Confusion matrix
            from sklearn.metrics import confusion_matrix
            labels = [f'{w:.3f}in' for w in WT_CLASSES_IN]
            cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))
            print(f"  Confusion matrix (rows=true, cols=pred):")
            header = '          ' + '  '.join(f'{l:>9}' for l in labels)
            print(f"  {header}")
            for i, row_cm in enumerate(cm):
                row_str = '  '.join(f'{v:9d}' for v in row_cm)
                print(f"  {labels[i]:>9}: {row_str}")

        # SHAP explainer
        explainer = shap.TreeExplainer(clf)
        with open(_MODELS_DIR / pkl_name, 'wb') as fh:
            pickle.dump(clf, fh)
        with open(_MODELS_DIR / shap_name, 'wb') as fh:
            pickle.dump({'explainer': explainer, 'feature_cols': avail}, fh)

        models[cls] = clf
        print(f"  Saved → {_MODELS_DIR / pkl_name}")

    return models


def predict(_df: pd.DataFrame, feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Inference: load XGBoost models, predict WT per row.

    wt_predicted = WT_CLASSES_IN[argmax(prob_vector)]  (inches)
    confidence   = max(prob_vector)
    shap_top3    = JSON string of top 3 SHAP features

    flag_for_review = 1 if:
      confidence < CONFIDENCE_THRESHOLD
      OR velocity_excursion == 1
      OR (lrc_excursion == 1 AND mag_unreliable == 1)
      OR abs(wt_predicted - wt_a_in) > 0.030 in

    Args:
        _df: original pipeline DataFrame (unused; kept for API symmetry)
        feature_matrix: output of build_feature_matrix()

    Returns:
        feature_matrix with prediction columns added
    """
    import shap

    result = feature_matrix.copy()
    result['wt_predicted_in'] = result['WT_A_in']
    result['confidence'] = 0.5
    result['shap_top3'] = '[]'
    result['flag_for_review'] = 0
    result['flag_reason'] = ''

    for cls, cls_types, pkl_name, shap_name in [
        ('PIPE', ['PIPE', 'TAP', 'AGM'], 'xgb_pipe.pkl', 'shap_pipe.pkl'),
        ('BEND', ['BEND'], 'xgb_bend.pkl', 'shap_bend.pkl'),
    ]:
        model_path = _MODELS_DIR / pkl_name
        shap_path = _MODELS_DIR / shap_name

        if not model_path.exists():
            continue

        with open(model_path, 'rb') as fh:
            clf = pickle.load(fh)
        with open(shap_path, 'rb') as fh:
            shap_data = pickle.load(fh)
        explainer = shap_data['explainer']
        feat_cols = shap_data['feature_cols']

        mask = result['component_class'].isin(cls_types) if 'component_class' in result.columns else \
               result['Type'].isin(cls_types)

        if not mask.any():
            continue

        sub = result[mask].copy()
        avail = [c for c in feat_cols if c in sub.columns]
        X = sub[avail].fillna(0).values

        probs = clf.predict_proba(X)
        pred_idx = np.argmax(probs, axis=1)
        confidences = probs[np.arange(len(probs)), pred_idx]
        pred_wt = np.array([_decode_wt(i) for i in pred_idx])

        # SHAP top 3
        try:
            shap_values = explainer.shap_values(X)
            if isinstance(shap_values, list):
                # Old SHAP API: list of (n_samples, n_features) arrays, one per class
                shap_for_pred = np.array(
                    [shap_values[pred_idx[i]][i] for i in range(len(pred_idx))]
                )
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                # New SHAP API: (n_samples, n_features, n_classes)
                shap_for_pred = np.array(
                    [shap_values[i, :, int(pred_idx[i])] for i in range(len(pred_idx))]
                )
            else:
                shap_for_pred = shap_values  # binary 2D case
        except Exception:
            shap_for_pred = np.zeros_like(X)

        shap_top3_list = []
        for i in range(len(sub)):
            row_shap = shap_for_pred[i]  # shape: (n_features,)
            top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
            top3 = [
                {
                    'feature': avail[int(j)],
                    'value': float(X[i, int(j)]),
                    'shap': float(row_shap[int(j)]),
                }
                for j in top_idx
            ]
            shap_top3_list.append(json.dumps(top3))

        # Flag for review
        flags: list[str] = []
        flag_arr = np.zeros(len(sub), dtype=int)
        for i in range(len(sub)):
            reasons = []
            if confidences[i] < CONFIDENCE_THRESHOLD:
                reasons.append('low_confidence')
            if sub.iloc[i].get('velocity_excursion', 0) == 1:
                reasons.append('velocity_excursion')
            if (sub.iloc[i].get('lrc_excursion', 0) == 1
                    and sub.iloc[i].get('mag_unreliable', 0) == 1):
                reasons.append('lrc+mag_unreliable')
            if abs(pred_wt[i] - sub.iloc[i]['WT_A_in']) > 0.030:
                reasons.append('wt_mismatch')
            if reasons:
                flag_arr[i] = 1
            flags.append(','.join(reasons))

        idx_list = sub.index.tolist()
        for i, df_idx in enumerate(idx_list):
            result.at[df_idx, 'wt_predicted_in'] = pred_wt[i]
            result.at[df_idx, 'confidence'] = round(float(confidences[i]), 4)
            result.at[df_idx, 'shap_top3'] = shap_top3_list[i]
            result.at[df_idx, 'flag_for_review'] = int(flag_arr[i])
            result.at[df_idx, 'flag_reason'] = flags[i]

    return result


def generate_explanation(row: dict) -> str:
    """
    Build rule-based explanation string for a Phase 2 flagged row.

    All numerical values include imperial units.
    Max 6 sentences.

    Args:
        row: dict of prediction + feature values for one component

    Returns:
        Explanation string
    """
    sentences: list[str] = []

    log_dist = row.get('log_dist_ft', row.get('Log Dist', 0))
    wt_a = row.get('WT_A_in', row.get('WT_A', 0))
    wt_pred = row.get('wt_predicted_in', wt_a)
    conf = row.get('confidence', 0.5)

    sentences.append(
        f"Component at {log_dist:.1f} ft — assigned {wt_a:.3f} in, "
        f"model predicts {wt_pred:.3f} in (confidence {conf:.0%})."
    )

    vel = row.get('vel_fps', row.get('vel', 0))
    if row.get('velocity_excursion', 0) == 1:
        sentences.append(
            f"Tool speed was {vel:.1f} ft/s (limit {VELOCITY_MAX_FPS} ft/s) — "
            f"magnetization may be inflated by speed effect."
        )

    lrc = row.get('LRC_in', row.get('LRC', 0))
    if row.get('lrc_excursion', 0) == 1:
        sentences.append(
            f"Lift-off (LRC) was {lrc:.3f} in (limit {LRC_MAX_IN:.3f} in) — "
            f"caliper measurement reliability reduced."
        )

    if row.get('lrc_high', 0) == 1:
        sentences.append(
            f"LRC above {LRC_HIGH_IN:.3f} in — WT_ID unreliable even after correction."
        )

    if row.get('mag_unreliable', 0) == 1:
        sentences.append(
            "Pipe is cased or sleeved — MAG signal includes external steel."
        )

    # SHAP top feature
    if len(sentences) < 6:
        shap_raw = row.get('shap_top3', '[]')
        try:
            shap_data = json.loads(shap_raw) if isinstance(shap_raw, str) else shap_raw
            if shap_data:
                top = shap_data[0]
                sentences.append(
                    f"Primary model driver: {top['feature']} = {top['value']:.3f} "
                    f"(pushes toward {wt_pred:.3f} in)."
                )
        except Exception:
            pass

    # Neighbor context
    if len(sentences) < 6:
        nbr_mode = row.get('neighbor_WT_A_mode', row.get('neighbor_wt_a_mode', wt_a))
        sentences.append(
            f"Surrounding {NEIGHBOR_WINDOW} joints have modal WT {nbr_mode:.3f} in."
        )

    # HMM correction
    if row.get('hmm_corrected', 0) == 1 and len(sentences) < 6:
        wt_smooth = row.get('wt_smoothed_in', wt_pred)
        sentences.append(
            f"Sequential smoother (HMM) changed assignment from {wt_pred:.3f} in "
            f"to {wt_smooth:.3f} in based on neighbor continuity."
        )

    return ' '.join(sentences[:6])
