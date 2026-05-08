"""
pipeline/phase2/hmm_smoother.py — HMM sequential smoother (Viterbi) for WT assignments.
Operates on WT class indices (dimensionless). Runs PIPE and BEND separately.
"""

from __future__ import annotations

import pathlib
import pickle
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import WT_CLASSES_IN, HMM_HIGH_CONF, MODELS_DIR

_HMM_PATH = pathlib.Path(MODELS_DIR) / 'hmm_params.pkl'


def _encode_wt(wt_a: float) -> int:
    """Encode WT value (inches) as index into WT_CLASSES_IN."""
    for i, cls in enumerate(WT_CLASSES_IN):
        if abs(wt_a - cls) <= 0.005:
            return i
    return int(np.argmin([abs(wt_a - c) for c in WT_CLASSES_IN]))


def _decode_wt(idx: int) -> float:
    """Decode WT class index back to inches."""
    if 0 <= idx < len(WT_CLASSES_IN):
        return WT_CLASSES_IN[idx]
    return WT_CLASSES_IN[0]


def estimate_hmm_matrices(feature_matrix: pd.DataFrame) -> dict:
    """
    Estimate HMM transition and emission matrices from high-confidence predictions.

    Uses rows where confidence >= HMM_HIGH_CONF as reliable samples.
    Separate matrices for PIPE and BEND.

    Args:
        feature_matrix: DataFrame with wt_predicted_in, confidence, component_class columns

    Returns:
        dict with 'PIPE' and 'BEND' sub-dicts, each containing:
            transition (n_classes × n_classes), emission (n_classes × n_classes),
            start_prob (n_classes,)
    """
    n = len(WT_CLASSES_IN)
    params: dict[str, Any] = {}

    for cls in ['PIPE', 'BEND']:
        sub = feature_matrix[feature_matrix.get('component_class', feature_matrix['Type']).isin(
            ['PIPE', 'TAP', 'AGM'] if cls == 'PIPE' else ['BEND']
        )].copy()

        high_conf = sub[sub.get('confidence', pd.Series(1.0, index=sub.index)) >= HMM_HIGH_CONF]

        # Transition matrix from WT_A sequences (actual observed transitions)
        trans = np.ones((n, n)) * 0.1  # Laplace smoothing
        wt_enc = np.array([_encode_wt(w) for w in sub['WT_A_in']])
        for i in range(len(wt_enc) - 1):
            trans[wt_enc[i], wt_enc[i + 1]] += 1.0
        trans = trans / trans.sum(axis=1, keepdims=True)

        # Emission matrix: P(predicted | true)
        emis = np.eye(n) * 5.0 + np.ones((n, n)) * 0.1  # strong diagonal prior
        if len(high_conf) > 0 and 'wt_predicted_in' in high_conf.columns:
            true_enc = np.array([_encode_wt(w) for w in high_conf['WT_A_in']])
            pred_enc = np.array([_encode_wt(w) for w in high_conf['wt_predicted_in']])
            for t, p in zip(true_enc, pred_enc):
                emis[t, p] += 1.0
        emis = emis / emis.sum(axis=1, keepdims=True)

        # Start probabilities from class frequency
        start = np.array([float((wt_enc == i).sum()) + 1.0 for i in range(n)])
        start = start / start.sum()

        params[cls] = {
            'transition': trans.tolist(),
            'emission': emis.tolist(),
            'start_prob': start.tolist(),
        }

    _HMM_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_HMM_PATH, 'wb') as fh:
        pickle.dump(params, fh)

    return params


def _viterbi(obs: np.ndarray, start: np.ndarray,
             trans: np.ndarray, emis: np.ndarray) -> np.ndarray:
    """
    Viterbi algorithm for sequence of observed WT class indices.

    Args:
        obs: array of observed (predicted) WT class indices
        start: start probability vector (n_classes,)
        trans: transition matrix (n_classes × n_classes)
        emis: emission matrix (n_classes × n_classes)

    Returns:
        Array of Viterbi-decoded (smoothed) WT class indices
    """
    T = len(obs)
    n = len(start)

    if T == 0:
        return np.array([], dtype=int)

    vit = np.zeros((T, n))
    backptr = np.zeros((T, n), dtype=int)

    vit[0] = np.log(start + 1e-12) + np.log(emis[:, obs[0]] + 1e-12)

    for t in range(1, T):
        for s in range(n):
            scores = vit[t - 1] + np.log(trans[:, s] + 1e-12)
            backptr[t, s] = int(np.argmax(scores))
            vit[t, s] = scores[backptr[t, s]] + np.log(emis[s, obs[t]] + 1e-12)

    # Backtrack
    path = np.zeros(T, dtype=int)
    path[T - 1] = int(np.argmax(vit[T - 1]))
    for t in range(T - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return path


def apply_hmm(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Apply HMM Viterbi smoother to predicted WT class sequences.

    Runs PIPE and BEND populations separately.
    Adds: wt_smoothed_in (inches), hmm_corrected (int 0/1), confidence_smoothed (float)

    Args:
        feature_matrix: DataFrame with wt_predicted_in and component_class columns

    Returns:
        feature_matrix with smoothing columns added
    """
    if not _HMM_PATH.exists():
        # Fallback: no smoothing
        feature_matrix = feature_matrix.copy()
        if 'wt_predicted_in' in feature_matrix.columns:
            feature_matrix['wt_smoothed_in'] = feature_matrix['wt_predicted_in']
        else:
            feature_matrix['wt_smoothed_in'] = feature_matrix['WT_A_in']
        feature_matrix['hmm_corrected'] = 0
        feature_matrix['confidence_smoothed'] = feature_matrix.get(
            'confidence', pd.Series(1.0, index=feature_matrix.index)
        )
        return feature_matrix

    with open(_HMM_PATH, 'rb') as fh:
        params = pickle.load(fh)

    df = feature_matrix.copy()
    df['wt_smoothed_in'] = df.get('wt_predicted_in', df['WT_A_in']).copy()
    df['hmm_corrected'] = 0
    df['confidence_smoothed'] = df.get('confidence', pd.Series(1.0, index=df.index)).copy()

    for cls, cls_types in [('PIPE', ['PIPE', 'TAP', 'AGM']), ('BEND', ['BEND'])]:
        mask = df['component_class'].isin(cls_types) if 'component_class' in df.columns else \
               df['Type'].isin(cls_types)
        sub_idx = df[mask].index.tolist()
        if not sub_idx:
            continue

        p = params.get(cls, {})
        if not p:
            continue

        start = np.array(p['start_prob'])
        trans = np.array(p['transition'])
        emis = np.array(p['emission'])

        pred_col = 'wt_predicted_in' if 'wt_predicted_in' in df.columns else 'WT_A_in'
        obs = np.array([_encode_wt(df.at[i, pred_col]) for i in sub_idx])
        smooth_idx = _viterbi(obs, start, trans, emis)

        for list_pos, df_idx in enumerate(sub_idx):
            smoothed_wt = _decode_wt(smooth_idx[list_pos])
            original_wt = df.at[df_idx, pred_col]
            df.at[df_idx, 'wt_smoothed_in'] = smoothed_wt
            if abs(smoothed_wt - original_wt) > 0.001:
                df.at[df_idx, 'hmm_corrected'] = 1

    return df
