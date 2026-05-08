"""
generate_sample_data.py — Creates data/raw/sample_pipeline.csv with 500 rows.
All lengths in feet. All WT values in inches.

Run: python generate_sample_data.py
"""

from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

from config import WT_CLASSES_IN, RAW_DIR

RNG = np.random.default_rng(42)


def _assign_wt_a(n_rows: int) -> np.ndarray:
    """Assign WT_A in segments per spec."""
    wt = np.empty(n_rows)
    wt[0:200]   = 0.315
    wt[200:350] = 0.280
    wt[350:450] = 0.375
    wt[450:500] = 0.315
    return wt


def _assign_types(n_rows: int) -> np.ndarray:
    """72% PIPE, 15% BEND, 5% TEE, 4% VALVE, 4% FLANGE."""
    types = RNG.choice(
        ['PIPE', 'BEND', 'TEE', 'VALVE', 'FLANGE'],
        size=n_rows,
        p=[0.72, 0.15, 0.05, 0.04, 0.04],
    )
    return types


def _pipe_lengths(types: np.ndarray) -> np.ndarray:
    """Generate pipe_length (ft) per component type."""
    n = len(types)
    lengths = np.empty(n)
    for i, t in enumerate(types):
        if t == 'PIPE':
            v = RNG.normal(39.4, 0.5)
            lengths[i] = float(np.clip(v, 38.0, 41.0))
        elif t == 'BEND':
            lengths[i] = RNG.uniform(10.0, 26.0)
        elif t == 'TEE':
            lengths[i] = RNG.uniform(1.6, 4.9)
        else:  # VALVE, FLANGE
            lengths[i] = RNG.uniform(1.0, 3.3)
    return lengths


def _mag_base(wt_a: np.ndarray, types: np.ndarray) -> np.ndarray:
    """MAG (kA/m) based on WT_A and Type."""
    mag_map = {0.250: 10.0, 0.280: 13.5, 0.315: 17.0, 0.375: 21.5, 0.500: 26.0}
    n = len(wt_a)
    mag = np.array([mag_map.get(w, 17.0) for w in wt_a])

    noise = RNG.normal(0, 1.2, n)
    mag += noise

    for i, t in enumerate(types):
        if t == 'BEND':
            mag[i] *= RNG.uniform(1.05, 1.15)
        elif t == 'TEE':
            mag[i] *= RNG.uniform(1.6, 2.0)
        elif t in ('FLANGE', 'VALVE'):
            mag[i] *= RNG.uniform(2.5, 3.5)

    return mag


def generate() -> pd.DataFrame:
    n_rows = 500
    wt_a = _assign_wt_a(n_rows)
    types = _assign_types(n_rows)
    pipe_lengths = _pipe_lengths(types)

    # ── Velocity ─────────────────────────────────────────────────────
    vel = RNG.uniform(1.5, 4.0, n_rows)
    speed_excursion_mask = RNG.random(n_rows) < 0.05
    vel[speed_excursion_mask] = RNG.uniform(10.0, 14.0, speed_excursion_mask.sum())

    # ── MAG ──────────────────────────────────────────────────────────
    mag = _mag_base(wt_a, types)
    mag[speed_excursion_mask] *= RNG.uniform(1.15, 1.25, speed_excursion_mask.sum())

    # ── LRC (inches) ─────────────────────────────────────────────────
    lrc = RNG.uniform(0.004, 0.016, n_rows)
    high_lrc_mask = RNG.random(n_rows) < 0.03
    lrc[high_lrc_mask] = RNG.uniform(0.021, 0.047, high_lrc_mask.sum())

    # ── WT_C — MAG-derived calculated WT (inches) ────────────────────
    wt_c = wt_a + RNG.normal(0, 0.010, n_rows)

    # ── WT_ID — caliper arm WT (inches) ─────────────────────────────
    wt_id = wt_a + RNG.normal(0, 0.006, n_rows)
    wt_id[high_lrc_mask] += RNG.uniform(0.012, 0.028, high_lrc_mask.sum())

    # ── YS (psi) ─────────────────────────────────────────────────────
    ys = RNG.normal(52000, 1800, n_rows)
    ys = np.clip(ys, 43000, 65000)

    # ── rho (nΩ·m) ───────────────────────────────────────────────────
    rho = RNG.uniform(170, 185, n_rows)

    # ── Cpt_Type ─────────────────────────────────────────────────────
    cpt_type = np.full(n_rows, '', dtype=object)
    pipe_idx = np.where(types == 'PIPE')[0]
    n_pipe = len(pipe_idx)
    cased_idx = RNG.choice(pipe_idx, size=max(1, int(n_pipe * 0.02)), replace=False)
    sleeved_idx = RNG.choice(
        np.setdiff1d(pipe_idx, cased_idx),
        size=max(1, int(n_pipe * 0.01)),
        replace=False,
    )
    for i in cased_idx:
        cpt_type[i] = 'cased section'
    for i in sleeved_idx:
        cpt_type[i] = 'sleeved'

    bend_idx = np.where(types == 'BEND')[0]
    for i in bend_idx:
        cpt_type[i] = RNG.choice(['bend 25D', 'bend 15D'])

    # ── Comment ──────────────────────────────────────────────────────
    comment_choices = [
        'road crossing', 'WT change noted', 'dent reported',
        'possible missed girth weld', 'above ground marker', 'river crossing',
    ]
    comment = np.full(n_rows, '', dtype=object)
    comment_mask = RNG.random(n_rows) < 0.03
    for i in np.where(comment_mask)[0]:
        comment[i] = RNG.choice(comment_choices)

    # ── Injected labeling errors ──────────────────────────────────────
    pipe_bend_idx = np.where((types == 'PIPE') | (types == 'BEND'))[0]
    n_pb = len(pipe_bend_idx)
    error_lower = RNG.choice(pipe_bend_idx, size=max(1, int(n_pb * 0.02)), replace=False)
    remaining = np.setdiff1d(pipe_bend_idx, error_lower)
    error_higher = RNG.choice(remaining, size=max(1, int(n_pb * 0.02)), replace=False)
    remaining2 = np.setdiff1d(remaining, error_higher)
    error_tee = RNG.choice(remaining2, size=max(1, int(n_pb * 0.01)), replace=False)

    n_errors = 0
    for i in error_lower:
        idx_cls = WT_CLASSES_IN.index(wt_a[i]) if wt_a[i] in WT_CLASSES_IN else -1
        if idx_cls > 0:
            wt_a[i] = WT_CLASSES_IN[idx_cls - 1]
            n_errors += 1

    for i in error_higher:
        idx_cls = WT_CLASSES_IN.index(wt_a[i]) if wt_a[i] in WT_CLASSES_IN else -1
        if idx_cls >= 0 and idx_cls < len(WT_CLASSES_IN) - 1:
            wt_a[i] = WT_CLASSES_IN[idx_cls + 1]
            n_errors += 1

    # TEE labeled as PIPE — keep Type='PIPE' but set MAG in TEE range
    tee_mag_map = {0.250: 16.0, 0.280: 21.6, 0.315: 27.2, 0.375: 34.4, 0.500: 41.6}
    for i in error_tee:
        base_tee = tee_mag_map.get(wt_a[i], 27.2)
        mag[i] = base_tee * RNG.uniform(1.0, 1.15) + RNG.normal(0, 1.2)
        n_errors += 1

    # ── Missing girth welds ───────────────────────────────────────────
    mgw_candidates = np.where(types == 'PIPE')[0]
    mgw_idx = RNG.choice(mgw_candidates, size=4, replace=False)
    for i in mgw_idx:
        pipe_lengths[i] = RNG.uniform(77.0, 80.4)  # ~78.7 ft = double normal

    # ── Log_Dist ─────────────────────────────────────────────────────
    log_dist = np.cumsum(np.concatenate([[0], pipe_lengths[:-1]]))

    df = pd.DataFrame({
        'Log Dist':    np.round(log_dist, 2),
        'Type':        types,
        'pipe length': np.round(pipe_lengths, 3),
        'Comment':     comment,
        'WT_A':        np.round(wt_a, 3),
        'WT_C':        np.round(wt_c, 4),
        'WT_ID':       np.round(wt_id, 4),
        'Cpt Type':    cpt_type,
        'YS':          np.round(ys, 0).astype(int),
        'MAG':         np.round(mag, 2),
        'vel':         np.round(vel, 3),
        'rho':         np.round(rho, 2),
        'LRC':         np.round(lrc, 4),
    })

    return df, speed_excursion_mask.sum(), high_lrc_mask.sum(), n_errors


def main() -> None:
    out_dir = pathlib.Path(RAW_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'sample_pipeline.csv'

    df, n_speed, n_lrc, n_err = generate()
    df.to_csv(out_path, index=False)

    print(f"\nGenerated {len(df)} rows → {out_path}")
    print("\nWT_A distribution (inches):")
    print(df['WT_A'].value_counts().sort_index().to_string())
    print("\nType distribution:")
    print(df['Type'].value_counts().to_string())
    print(f"\nSpeed excursion rows injected : {n_speed}")
    print(f"High LRC rows injected        : {n_lrc}")
    print(f"Labeling errors injected      : {n_err}")
    print(f"\nMissing girth weld rows       : 4 (pipe_length ≈ 78.7 ft)")


if __name__ == '__main__':
    main()
