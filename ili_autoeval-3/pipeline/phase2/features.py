"""
pipeline/phase2/features.py — Feature engineering for Phase 2 WT assignment.
All units imperial: lengths in feet, WT in inches, vel in ft/s, YS in psi.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import NEIGHBOR_WINDOW, PIPE_EQUIVALENT_TYPES, BEND_EQUIVALENT_TYPES, ROOT as _ROOT

_FEATURES_DIR = _ROOT / 'data' / 'features'


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build feature matrix for Phase 2 model.

    Filters to PIPE and BEND only (EXCLUDE_FROM_PHASE2 removed).
    Sorts by log_dist_ft before rolling computations.

    Features:
        Direct: component_class_encoded, MAG_corr, WT_C_in, WT_ID_corr_in,
                YS_psi, joint_length_ft, vel_fps, LRC_in, rho
        Delta: delta_WT_C, delta_WT_ID, delta_MAG
        Binary flags: velocity_excursion, lrc_excursion, lrc_high,
                      mag_unreliable, is_cased, is_sleeved, WT_ID_missing, YS_missing
        Neighbor: neighbor_MAG_mean, neighbor_MAG_std, neighbor_WT_C_mean,
                  neighbor_WT_ID_mean, neighbor_WT_A_mode, neighbor_YS_mean
        YS outliers: YS_zscore, YS_modified_zscore

    Args:
        df: corrected pipeline DataFrame

    Returns:
        Feature DataFrame including log_dist_ft and WT_A_in for joining.
    """
    df = df.copy()

    # ── Normalise column names ────────────────────────────────────────
    if 'log_dist_ft' not in df.columns:
        df['log_dist_ft'] = pd.to_numeric(df.get('Log Dist', 0), errors='coerce').fillna(0)
    if 'WT_A_in' not in df.columns:
        df['WT_A_in'] = pd.to_numeric(df.get('WT_A', 0), errors='coerce').fillna(0)
    if 'pipe_length_ft' not in df.columns:
        df['pipe_length_ft'] = pd.to_numeric(df.get('pipe length', 0), errors='coerce').fillna(0)

    # ── Filter to PIPE and BEND ───────────────────────────────────────
    keep_types = set(PIPE_EQUIVALENT_TYPES) | set(BEND_EQUIVALENT_TYPES)
    mask = df['Type'].isin(keep_types) & (df.get('exclude_from_phase2', 0) == 0)
    df = df[mask].copy()

    df = df.sort_values('log_dist_ft').reset_index(drop=True)

    # ── Component class encoding ──────────────────────────────────────
    def _cls_encode(t: str) -> int:
        if t in PIPE_EQUIVALENT_TYPES:
            return 0
        if t in BEND_EQUIVALENT_TYPES:
            return 1
        return 0
    df['component_class_encoded'] = df['Type'].map(_cls_encode).astype(int)
    df['component_class'] = df['Type'].map(
        lambda t: 'PIPE' if t in PIPE_EQUIVALENT_TYPES else 'BEND'
    )

    # ── Direct measurement features ───────────────────────────────────
    df['MAG_corr'] = pd.to_numeric(df.get('MAG_corr', df.get('MAG', 0)), errors='coerce').fillna(0)
    df['WT_C_in'] = pd.to_numeric(df.get('WT_C', 0), errors='coerce').fillna(df['WT_A_in'])
    df['vel_fps'] = pd.to_numeric(df.get('vel', 0), errors='coerce').fillna(0)
    df['LRC_in'] = pd.to_numeric(df.get('LRC_in', df.get('LRC', 0)), errors='coerce').fillna(0)
    df['rho'] = pd.to_numeric(df.get('rho', 180), errors='coerce').fillna(180)
    df['joint_length_ft'] = df['pipe_length_ft']

    # ── WT_ID with missing handling ───────────────────────────────────
    wt_id_raw = pd.to_numeric(df.get('WT_ID_corr_in', df.get('WT_ID', np.nan)), errors='coerce')
    df['WT_ID_missing'] = wt_id_raw.isna().astype(int)
    df['WT_ID_corr_in'] = wt_id_raw.fillna(df['WT_C_in'])

    # ── YS with missing handling ──────────────────────────────────────
    ys_raw = pd.to_numeric(df.get('YS', np.nan), errors='coerce')
    df['YS_missing'] = ys_raw.isna().astype(int)
    df['YS_psi'] = ys_raw.fillna(0)

    # ── Binary flags ─────────────────────────────────────────────────
    for col in ['velocity_excursion', 'lrc_excursion', 'lrc_high',
                'mag_unreliable', 'is_cased', 'is_sleeved']:
        df[col] = df.get(col, pd.Series(0, index=df.index)).fillna(0).astype(int)

    # ── Delta features ────────────────────────────────────────────────
    df['delta_WT_C'] = df['WT_C_in'] - df['WT_A_in']
    df['delta_WT_ID'] = df['WT_ID_corr_in'] - df['WT_A_in']

    # group mean MAG_corr per component_class
    grp_mag_mean = df.groupby('component_class')['MAG_corr'].transform('mean')
    df['delta_MAG'] = df['MAG_corr'] - grp_mag_mean

    # ── Neighbor context (rolling) ────────────────────────────────────
    def _rolling_mode(series: pd.Series, window: int) -> pd.Series:
        result = []
        vals = series.values
        for i in range(len(vals)):
            lo = max(0, i - window // 2)
            hi = min(len(vals), i + window // 2 + 1)
            window_vals = vals[lo:hi]
            unique, counts = np.unique(window_vals[~np.isnan(window_vals.astype(float))], return_counts=True)
            if len(unique) == 0:
                result.append(np.nan)
            else:
                result.append(float(unique[np.argmax(counts)]))
        return pd.Series(result, index=series.index)

    df['neighbor_MAG_mean'] = df['MAG_corr'].rolling(NEIGHBOR_WINDOW, min_periods=1, center=True).mean()
    df['neighbor_MAG_std'] = df['MAG_corr'].rolling(NEIGHBOR_WINDOW, min_periods=1, center=True).std().fillna(0)
    df['neighbor_WT_C_mean'] = df['WT_C_in'].rolling(NEIGHBOR_WINDOW, min_periods=1, center=True).mean()
    df['neighbor_WT_ID_mean'] = df['WT_ID_corr_in'].rolling(NEIGHBOR_WINDOW, min_periods=1, center=True).mean()
    df['neighbor_WT_A_mode'] = _rolling_mode(df['WT_A_in'], NEIGHBOR_WINDOW)
    df['neighbor_YS_mean'] = df['YS_psi'].rolling(NEIGHBOR_WINDOW, min_periods=1, center=True).mean()

    # ── YS outlier features ───────────────────────────────────────────
    df['YS_zscore'] = 0.0
    df['YS_modified_zscore'] = 0.0
    for (_cls, _wt), grp in df.groupby(['component_class', 'WT_A_in']):
        idx = grp.index
        valid = grp.loc[grp['YS_missing'] == 0, 'YS_psi'].replace(0, np.nan).dropna()
        if valid.empty:
            continue
        mu = float(valid.mean())
        sigma = float(valid.std()) or 1.0
        median_ys = float(valid.median())
        mad_ys = float((valid - median_ys).abs().median()) or 1.0
        not_missing = grp['YS_missing'] == 0
        df.loc[idx[not_missing], 'YS_zscore'] = (
            (grp.loc[not_missing, 'YS_psi'] - mu) / sigma
        ).values
        df.loc[idx[not_missing], 'YS_modified_zscore'] = (
            0.6745 * (grp.loc[not_missing, 'YS_psi'] - median_ys) / mad_ys
        ).values

    # ── Save feature names ────────────────────────────────────────────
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

    _FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(_FEATURES_DIR / 'feature_names.txt', 'w') as fh:
        fh.write('\n'.join(feature_cols))

    # Fill any remaining NaN in feature cols
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df
