"""
pipeline/phase2/correction.py — Velocity and LRC confounder correction.
All units imperial. Uses Phase 1 corrected types from DB.
"""

from __future__ import annotations

import pathlib
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import (
    VELOCITY_MAX_FPS, LRC_MAX_IN, LRC_HIGH_IN, MODELS_DIR, DB_PATH,
)

_LOWESS_PATH = pathlib.Path(MODELS_DIR) / 'lowess_params.pkl'
_LRC_PATH = pathlib.Path(MODELS_DIR) / 'lrc_correction_params.pkl'


def load_phase1_corrected_types(run_id: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Join Phase 1 decisions onto df by log_dist_ft.
    Replaces Type with type_final where a decision exists.
    Marks 'exclude' decisions for exclusion from Phase 2.

    Args:
        run_id: current run identifier
        df: pipeline DataFrame with 'Log Dist' and 'Type' columns

    Returns:
        df with corrected 'Type' column and 'exclude_from_phase2' flag (int 0/1)
    """
    import sqlite3
    db_path = pathlib.Path(DB_PATH)
    df = df.copy()
    df['exclude_from_phase2'] = 0

    if not db_path.exists():
        return df

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT log_dist_ft, type_final, decision FROM phase1_decisions WHERE run_id=?",
            (run_id,),
        ).fetchall()

    if not rows:
        return df

    decisions = {float(r['log_dist_ft']): dict(r) for r in rows}

    for i, row in df.iterrows():
        ld = float(row.get('Log Dist', row.get('log_dist_ft', -1)))
        if ld in decisions:
            d = decisions[ld]
            if d['decision'] == 'exclude':
                df.at[i, 'exclude_from_phase2'] = 1
            elif d['type_final']:
                df.at[i, 'Type'] = d['type_final']

    return df


def velocity_mag_correction(df: pd.DataFrame) -> pd.DataFrame:
    """
    Correct MAG (kA/m) for velocity skin effect using LOWESS.

    Reference set: rows with velocity within spec (vel <= VELOCITY_MAX_FPS).
    Fits LOWESS curve of MAG vs vel on reference set.
    Correction = LOWESS(vel) - LOWESS(nominal_vel).
    Nominal velocity = median of reference set velocity.

    Saves LOWESS parameters to data/models/lowess_params.pkl.

    Args:
        df: DataFrame with 'MAG' (kA/m) and 'vel' (ft/s) columns

    Returns:
        df with added columns:
            MAG_corr (kA/m) — corrected magnetization
            velocity_excursion (int 0/1) — 1 if vel > VELOCITY_MAX_FPS
    """
    df = df.copy()
    vel = pd.to_numeric(df.get('vel', df.get('vel', 0)), errors='coerce').fillna(0).values
    mag = pd.to_numeric(df.get('MAG', 0), errors='coerce').fillna(0).values

    excursion = (vel > VELOCITY_MAX_FPS).astype(int)
    df['velocity_excursion'] = excursion

    ref_mask = excursion == 0
    if ref_mask.sum() < 5:
        df['MAG_corr'] = mag
        _LOWESS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_LOWESS_PATH, 'wb') as fh:
            pickle.dump({'method': 'identity'}, fh)
        return df

    vel_ref = vel[ref_mask]
    mag_ref = mag[ref_mask]
    nominal_vel = float(np.median(vel_ref))

    sort_idx = np.argsort(vel_ref)
    smoothed = lowess(mag_ref[sort_idx], vel_ref[sort_idx], frac=0.4, return_sorted=True)
    vel_smooth = smoothed[:, 0]
    mag_smooth = smoothed[:, 1]

    # Interpolate LOWESS at each data point velocity
    mag_at_vel = np.interp(vel, vel_smooth, mag_smooth,
                           left=mag_smooth[0], right=mag_smooth[-1])
    mag_at_nominal = float(np.interp(nominal_vel, vel_smooth, mag_smooth,
                                     left=mag_smooth[0], right=mag_smooth[-1]))

    mag_corr = mag - (mag_at_vel - mag_at_nominal)
    df['MAG_corr'] = np.round(mag_corr, 4)

    _LOWESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_LOWESS_PATH, 'wb') as fh:
        pickle.dump({
            'method': 'lowess',
            'vel_smooth': vel_smooth.tolist(),
            'mag_smooth': mag_smooth.tolist(),
            'nominal_vel_fps': nominal_vel,
        }, fh)

    return df


def lrc_wt_id_correction(df: pd.DataFrame) -> pd.DataFrame:
    """
    Correct WT_ID (inches) for LRC lift-off offset using linear regression.

    Reference set: LRC <= LRC_MAX_IN AND velocity_excursion == 0.
    Fits: (WT_ID - WT_A) ~ LRC  (both in inches)
    Correction: WT_ID_corr = WT_ID - (slope * LRC + intercept)

    Saves params to data/models/lrc_correction_params.pkl.

    Args:
        df: DataFrame with WT_ID (in), WT_A_in (in), LRC_in (in),
            velocity_excursion (int) columns

    Returns:
        df with added columns:
            WT_ID_corr_in (inches) — corrected caliper WT
            lrc_excursion (int 0/1) — 1 if LRC > LRC_MAX_IN
            lrc_high (int 0/1) — 1 if LRC > LRC_HIGH_IN
    """
    df = df.copy()

    lrc = pd.to_numeric(df.get('LRC_in', df.get('LRC', 0)), errors='coerce').fillna(0).values
    wt_id = pd.to_numeric(df.get('WT_ID', 0), errors='coerce').fillna(np.nan).values
    wt_a = pd.to_numeric(df.get('WT_A_in', df.get('WT_A', 0)), errors='coerce').fillna(0).values
    vel_exc = df.get('velocity_excursion', pd.Series(0, index=df.index)).values

    df['lrc_excursion'] = (lrc > LRC_MAX_IN).astype(int)
    df['lrc_high'] = (lrc > LRC_HIGH_IN).astype(int)

    ref_mask = (lrc <= LRC_MAX_IN) & (vel_exc == 0) & ~np.isnan(wt_id)
    if ref_mask.sum() < 3:
        df['WT_ID_corr_in'] = wt_id
        _LRC_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_LRC_PATH, 'wb') as fh:
            pickle.dump({'slope': 0.0, 'intercept': 0.0, 'method': 'identity'}, fh)
        return df

    target = (wt_id - wt_a)[ref_mask]
    predictor = lrc[ref_mask].reshape(-1, 1)

    from numpy.linalg import lstsq
    A = np.column_stack([predictor, np.ones(len(predictor))])
    coeffs, _, _, _ = lstsq(A, target, rcond=None)
    slope, intercept = float(coeffs[0]), float(coeffs[1])

    wt_id_corr = wt_id - (slope * lrc + intercept)
    df['WT_ID_corr_in'] = np.round(wt_id_corr, 4)

    _LRC_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_LRC_PATH, 'wb') as fh:
        pickle.dump({'slope': slope, 'intercept': intercept, 'method': 'linear'}, fh)

    return df


def apply_cased_sleeved_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse Cpt_Type column for 'cased' and 'sleeved' keywords.

    Args:
        df: DataFrame with 'Cpt Type' column

    Returns:
        df with added columns:
            is_cased (int 0/1)
            is_sleeved (int 0/1)
            mag_unreliable (int 0/1) — 1 if cased or sleeved
    """
    df = df.copy()
    cpt = df.get('Cpt Type', pd.Series('', index=df.index)).fillna('').str.lower()
    df['is_cased'] = cpt.str.contains('cased').astype(int)
    df['is_sleeved'] = cpt.str.contains('sleeved').astype(int)
    df['mag_unreliable'] = ((df['is_cased'] == 1) | (df['is_sleeved'] == 1)).astype(int)
    return df


def apply_all_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master correction pipeline. Applies in order:
      1. apply_cased_sleeved_flags
      2. velocity_mag_correction
      3. lrc_wt_id_correction

    Args:
        df: pipeline DataFrame

    Returns:
        df with all correction columns added
    """
    df = apply_cased_sleeved_flags(df)
    df = velocity_mag_correction(df)
    df = lrc_wt_id_correction(df)
    return df
