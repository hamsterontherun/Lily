"""
pipeline/phase1/rules.py — Hard engineering rule checks with calibrated thresholds.
All thresholds loaded from calibrated_thresholds.json (statistically derived).
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from config import (
    PIPE_EQUIVALENT_TYPES, VELOCITY_MAX_FPS, LRC_MAX_IN, LRC_HIGH_IN,
)


def _get_mag_threshold(thresholds: dict, wt_a_in: float) -> float:
    """Look up MAG tee threshold for a given WT, with nearest fallback."""
    mag_dict = thresholds.get('mag_tee_threshold_kam', {})
    key = str(round(float(wt_a_in), 3))
    if key in mag_dict:
        return float(mag_dict[key])
    # nearest WT class
    keys = [float(k) for k in mag_dict]
    if not keys:
        return 30.0
    nearest = min(keys, key=lambda x: abs(x - wt_a_in))
    return float(mag_dict[str(nearest)])


def _get_length_fence(thresholds: dict, wt_a_in: float) -> float:
    """Look up joint length upper fence for a given WT."""
    jl_dict = thresholds.get('joint_length_upper_fence_ft', {})
    key = f'PIPE_{round(float(wt_a_in), 3)}'
    if key in jl_dict:
        return float(jl_dict[key])
    return 60.0


def run_all_rules(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """
    Run all Phase 1 engineering rule checks.

    Args:
        df: pipeline DataFrame with component_class, WT_A_in, pipe_length_ft,
            MAG, Type, Cpt_Type columns (as configured in config.py)
        thresholds: calibrated thresholds dict from load_thresholds()

    Returns:
        df with added columns:
            rule_ids (str), rule_descs (str), severity (str), flag_phase1 (int)
    """
    df = df.copy()
    df['rule_ids'] = ''
    df['rule_descs'] = ''
    df['severity'] = ''
    df['flag_phase1'] = 0

    is_cased = df.get('is_cased', pd.Series(0, index=df.index)).astype(bool)
    is_sleeved = df.get('is_sleeved', pd.Series(0, index=df.index)).astype(bool)

    median_pipe_length = df.loc[df['component_class'] == 'PIPE', 'pipe_length_ft'].median()
    if pd.isna(median_pipe_length):
        median_pipe_length = 39.4

    # Compute per-WT mean MAG for PIPE component rows (for R04)
    pipe_mag_by_wt: dict[float, float] = {}
    for wt_val in df['WT_A_in'].unique():
        mask = (df['component_class'] == 'PIPE') & np.isclose(df['WT_A_in'], wt_val, atol=0.001)
        vals = df.loc[mask, 'MAG']
        if len(vals) > 0:
            pipe_mag_by_wt[float(wt_val)] = float(vals.mean())

    def _get_pipe_mean_mag(wt: float) -> float:
        if wt in pipe_mag_by_wt:
            return pipe_mag_by_wt[wt]
        # nearest
        if not pipe_mag_by_wt:
            return 17.0
        return pipe_mag_by_wt[min(pipe_mag_by_wt, key=lambda x: abs(x - wt))]

    rule_ids_list: list[str] = ['' for _ in range(len(df))]
    rule_descs_list: list[str] = ['' for _ in range(len(df))]
    severity_list: list[str] = ['' for _ in range(len(df))]

    def _append(i: int, rid: str, desc: str, sev: str) -> None:
        rule_ids_list[i] = (rule_ids_list[i] + ',' + rid).lstrip(',')
        rule_descs_list[i] = (rule_descs_list[i] + ' | ' + desc).lstrip(' | ')
        # escalate severity: error > warning
        if sev == 'error' or severity_list[i] != 'error':
            severity_list[i] = sev

    # ── R01: Possible missing girth weld ─────────────────────────────
    for i, row in df.iterrows():
        if row['component_class'] != 'PIPE':
            continue
        fence = _get_length_fence(thresholds, row['WT_A_in'])
        if row['pipe_length_ft'] > fence:
            desc = (
                f"Joint length {row['pipe_length_ft']:.1f} ft exceeds the Tukey far "
                f"fence ({fence:.1f} ft) for this WT group — possible missed girth weld."
            )
            _append(i, 'R01', desc, 'warning')

    # ── R02: Possible tee labeled as tap or pipe ──────────────────────
    for i, row in df.iterrows():
        if row['component_class'] not in ('PIPE', 'BEND'):
            continue
        thr = _get_mag_threshold(thresholds, row['WT_A_in'])
        if row['MAG'] > thr and row['pipe_length_ft'] < median_pipe_length * 0.5:
            desc = (
                f"MAG {row['MAG']:.1f} kA/m exceeds the GMM-derived tee boundary "
                f"({thr:.1f} kA/m) for this WT group, combined with short joint "
                f"{row['pipe_length_ft']:.1f} ft — likely a tee assigned as pipe/tap."
            )
            _append(i, 'R02', desc, 'error')

    # ── R03: Bend missing parameters ─────────────────────────────────
    has_angle = 'bend_angle' in df.columns
    has_radius = 'bend_radius' in df.columns
    if has_angle or has_radius:
        for i, row in df.iterrows():
            if row['Type'] != 'BEND':
                continue
            angle_bad = has_angle and (pd.isna(row['bend_angle']) or row['bend_angle'] == 0)
            radius_bad = has_radius and (pd.isna(row['bend_radius']) or row['bend_radius'] == 0)
            if angle_bad or radius_bad:
                desc = "Bend component has zero or missing bend angle/radius parameters."
                _append(i, 'R03', desc, 'error')

    # ── R04: Possible stopper tee — reclassify as pipe ────────────────
    for i, row in df.iterrows():
        if row['Type'] != 'TEE':
            continue
        mean_pipe_mag = _get_pipe_mean_mag(row['WT_A_in'])
        if (row['MAG'] < mean_pipe_mag * 1.10
                and row['pipe_length_ft'] > median_pipe_length * 0.60):
            desc = (
                f"TEE has pipe-like MAG ({row['MAG']:.1f} kA/m) and joint length "
                f"({row['pipe_length_ft']:.1f} ft) — likely a stopper tee, consider "
                f"reclassifying as PIPE."
            )
            _append(i, 'R04', desc, 'warning')

    # ── R05: Suspiciously short pipe joint ───────────────────────────
    for i, row in df.iterrows():
        if row['component_class'] != 'PIPE':
            continue
        if row['pipe_length_ft'] < 3.3:
            desc = (
                f"Joint length {row['pipe_length_ft']:.2f} ft is unusually short "
                f"for a pipe — possible data entry error or missing component."
            )
            _append(i, 'R05', desc, 'warning')

    # ── R06: Cased/sleeved MAG anomaly ───────────────────────────────
    for i, row in df.iterrows():
        if not (is_cased.iloc[i] or is_sleeved.iloc[i]):
            continue
        thr = _get_mag_threshold(thresholds, row['WT_A_in']) * 0.85
        if row['MAG'] > thr:
            desc = (
                f"Cased/sleeved pipe shows elevated MAG {row['MAG']:.1f} kA/m — "
                f"verify casing extent and confirm it is correctly marked."
            )
            _append(i, 'R06', desc, 'warning')

    # ── R07: Consecutive WT jump ─────────────────────────────────────
    from config import EXCLUDE_FROM_PHASE2
    exclude_types = set(EXCLUDE_FROM_PHASE2)
    for i in range(1, len(df)):
        curr = df.iloc[i]
        prev = df.iloc[i - 1]
        if curr['Type'] in exclude_types or prev['Type'] in exclude_types:
            continue
        if abs(curr['WT_A_in'] - prev['WT_A_in']) > 0.100:
            desc = (
                f"WT changes from {prev['WT_A_in']:.3f} in to {curr['WT_A_in']:.3f} in "
                f"between consecutive joints — verify this transition is intentional."
            )
            _append(i, 'R07', desc, 'warning')

    df['rule_ids'] = rule_ids_list
    df['rule_descs'] = rule_descs_list
    df['severity'] = severity_list
    df['flag_phase1'] = (df['rule_ids'] != '').astype(int)

    return df


def generate_phase1_explanation(row: dict, thresholds: dict) -> str:
    """
    Build plain-text explanation for a Phase 1 flagged component.

    Args:
        row: dict with flag + classifier fields
        thresholds: calibrated thresholds dict

    Returns:
        Multi-sentence explanation string (max 6 sentences).
    """
    sentences: list[str] = []

    opening = (
        f"Component at {row.get('log_dist_ft', row.get('Log Dist', 0)):.1f} ft — "
        f"Type: {row.get('Type', 'UNKNOWN')}, "
        f"Length: {row.get('pipe_length_ft', 0):.1f} ft, "
        f"MAG: {row.get('MAG', 0):.1f} kA/m, "
        f"WT assigned: {row.get('WT_A_in', 0):.3f} in."
    )
    sentences.append(opening)

    # Append each triggered rule description
    rule_descs = row.get('rule_descs', '')
    if rule_descs:
        for part in rule_descs.split(' | '):
            part = part.strip()
            if part and len(sentences) < 5:
                sentences.append(part)

    # Classifier disagreement
    if row.get('classifier_disagrees', 0) and len(sentences) < 6:
        sentences.append(
            f"The Random Forest classifier predicts {row.get('predicted_type', '?')} "
            f"(confidence {row.get('classifier_conf', 0):.0%}) vs. the assigned "
            f"type {row.get('Type', '?')}."
        )

    return ' '.join(sentences)
