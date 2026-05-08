"""
train_phase2.py — Standalone training script for ILI-AutoEval Phase 2 models.

Usage: python train_phase2.py --input data/raw/sample_pipeline.csv
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from config import (
    WT_CLASSES_IN, WT_SNAP_TOLERANCE_IN,
    PIPE_EQUIVALENT_TYPES, BEND_EQUIVALENT_TYPES, EXCLUDE_FROM_PHASE2,
    COL_LOG_DIST, COL_TYPE, COL_LENGTH, COL_WT_A, COL_WT_C, COL_WT_ID,
    COL_CPT_TYPE, COL_YS, COL_MAG, COL_VEL, COL_RHO, COL_LRC, MODELS_DIR,
)


def snap_wt(wt: float) -> float:
    """Snap WT_A to nearest WT_CLASSES_IN if within tolerance."""
    nearest = min(WT_CLASSES_IN, key=lambda x: abs(x - wt))
    if abs(nearest - wt) <= WT_SNAP_TOLERANCE_IN:
        return nearest
    return wt


def assign_component_class(type_val: str) -> str:
    if type_val in PIPE_EQUIVALENT_TYPES:
        return 'PIPE'
    if type_val in BEND_EQUIVALENT_TYPES:
        return 'BEND'
    return 'EXCLUDE'


def main() -> None:
    parser = argparse.ArgumentParser(description='Train ILI-AutoEval Phase 2 models')
    parser.add_argument('--input', required=True, help='Path to input CSV')
    args = parser.parse_args()

    input_path = pathlib.Path(args.input)
    if not input_path.exists():
        print(f'ERROR: Input file not found: {input_path}')
        sys.exit(1)

    print(f'\n{"="*60}')
    print(' ILI-AutoEval — Training Pipeline')
    print(f'{"="*60}')
    print(f'Input: {input_path}')

    # ── Step 1: Load CSV ──────────────────────────────────────────────
    print('\n[1/12] Loading CSV and validating columns…')
    df = pd.read_csv(input_path)
    required = [COL_LOG_DIST, COL_TYPE, COL_LENGTH, COL_WT_A,
                COL_WT_C, COL_WT_ID, COL_MAG, COL_VEL, COL_LRC]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f'  WARNING: Missing columns: {missing}')
    print(f'  Loaded {len(df):,} rows, {len(df.columns)} columns.')

    # ── Step 2: Snap WT_A ─────────────────────────────────────────────
    print('\n[2/12] Snapping WT_A to nearest class…')
    df['WT_A_in'] = df[COL_WT_A].apply(snap_wt)
    out_of_range = df[~df['WT_A_in'].isin(WT_CLASSES_IN)][COL_LOG_DIST]
    if len(out_of_range) > 0:
        print(f'  {len(out_of_range)} rows with WT_A outside tolerance:')
        print(f'  Log_Dist: {out_of_range.values[:10]}')
    else:
        print(f'  All WT_A values snapped successfully.')
    print(f'  WT_A distribution: {df["WT_A_in"].value_counts().to_dict()}')

    # Internal name mapping
    df['log_dist_ft'] = df[COL_LOG_DIST]
    df['pipe_length_ft'] = df[COL_LENGTH]
    df['LRC_in'] = df[COL_LRC]
    df['WT_C_in'] = df[COL_WT_C]
    df['WT_ID_in'] = df[COL_WT_ID]

    # ── Step 3: Assign component_class ───────────────────────────────
    print('\n[3/12] Assigning component_class…')
    df['component_class'] = df[COL_TYPE].map(assign_component_class)
    print(f'  {df["component_class"].value_counts().to_dict()}')

    # ── Step 4: Phase 1 calibration ──────────────────────────────────
    print('\n[4/12] Running Phase 1 calibration…')
    from pipeline.phase1 import calibrate
    from pipeline.phase2.correction import apply_cased_sleeved_flags
    df = apply_cased_sleeved_flags(df)
    thresholds = calibrate.run_all_calibrations(df)

    # ── Step 5: Phase 1 rules ─────────────────────────────────────────
    print('\n[5/12] Running Phase 1 rules…')
    from pipeline.phase1 import rules
    df = rules.run_all_rules(df, thresholds)
    total_flagged = df['flag_phase1'].sum()
    print(f'  Total flagged: {total_flagged}')
    for rid in ['R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07']:
        cnt = df['rule_ids'].str.contains(rid, na=False).sum()
        if cnt:
            print(f'  {rid}: {cnt} flags')

    # ── Step 6: Train Phase 1 RF classifier ──────────────────────────
    print('\n[6/12] Training Phase 1 RF classifier…')
    from pipeline.phase1 import classifier
    clf = classifier.train_component_classifier(df)

    # PR calibration with dummy labels (no confirmed decisions yet)
    clf_threshold = thresholds.get('classifier_conf_threshold', 0.70)
    print(f'  Classifier confidence threshold: {clf_threshold:.2f}')

    # ── Step 7: Phase 2 corrections ───────────────────────────────────
    print('\n[7/12] Applying Phase 2 corrections…')
    from pipeline.phase2 import correction
    df = correction.velocity_mag_correction(df)
    df = correction.lrc_wt_id_correction(df)
    speed_exc = df['velocity_excursion'].sum()
    lrc_exc = df['lrc_excursion'].sum()
    print(f'  Speed excursions: {speed_exc}')
    print(f'  LRC excursions: {lrc_exc}')

    # ── Step 8: Phase 2 features ──────────────────────────────────────
    print('\n[8/12] Building Phase 2 feature matrix…')
    from pipeline.phase2 import features as feat_mod
    feat_matrix = feat_mod.build_feature_matrix(df)
    print(f'  Feature matrix shape: {feat_matrix.shape}')
    print(f'  Component classes: {feat_matrix["component_class"].value_counts().to_dict()}')

    # ── Step 9: Cleanlab ─────────────────────────────────────────────
    print('\n[9/12] Running Cleanlab noisy label detection…')
    from pipeline.phase2 import cleanlab_check
    feat_matrix = cleanlab_check.run_cleanlab(feat_matrix)
    n_flagged = (feat_matrix['cleanlab_confidence'] < 0.30).sum()
    print(f'  Cleanlab flagged: {n_flagged} potential mislabeled rows')
    if n_flagged > 0:
        suspects = feat_matrix[feat_matrix['cleanlab_confidence'] < 0.30].nsmallest(20, 'cleanlab_confidence')
        print(f'  Top suspects (log_dist_ft | WT_A_in | confidence):')
        for _, row in suspects.iterrows():
            print(f'    {row["log_dist_ft"]:.1f} ft | {row["WT_A_in"]:.3f} in | '
                  f'{row["cleanlab_confidence"]:.3f}')

    # ── Step 10: Check for cleaned labels ────────────────────────────
    print('\n[10/12] Checking for manually cleaned labels…')
    from config import MODELS_DIR
    cleaned_path = pathlib.Path(MODELS_DIR) / 'cleaned_labels.csv'
    if cleaned_path.exists():
        cleaned = pd.read_csv(cleaned_path)
        print(f'  Found {len(cleaned)} cleaned labels. Applying…')
        # Merge cleaned labels
        feat_matrix = feat_matrix.merge(
            cleaned[['log_dist_ft', 'WT_A_cleaned']],
            on='log_dist_ft', how='left'
        )
        mask = feat_matrix['WT_A_cleaned'].notna()
        feat_matrix.loc[mask, 'WT_A_in'] = feat_matrix.loc[mask, 'WT_A_cleaned']
        feat_matrix.drop(columns=['WT_A_cleaned'], inplace=True)
        print(f'  Applied {mask.sum()} cleaned labels.')
    else:
        print('  No cleaned labels file found. Using original WT_A labels.')

    # ── Step 11: Train Phase 2 XGBoost models ─────────────────────────
    print('\n[11/12] Training Phase 2 XGBoost models…')
    from pipeline.phase2 import model as p2_model
    models = p2_model.train_models(feat_matrix)
    if not models:
        print('  WARNING: No models were trained (insufficient data).')

    # ── Step 12: Estimate HMM matrices ───────────────────────────────
    print('\n[12/12] Estimating HMM transition/emission matrices…')
    from pipeline.phase2 import hmm_smoother

    # Run a quick predict pass to get wt_predicted_in for HMM estimation
    try:
        feat_with_pred = p2_model.predict(df, feat_matrix)
        hmm_params = hmm_smoother.estimate_hmm_matrices(feat_with_pred)
        print(f'  HMM matrices saved for: {list(hmm_params.keys())}')
    except Exception as exc:
        print(f'  HMM estimation skipped: {exc}')

    print(f'\n{"="*60}')
    print(' Training complete. Run: python app.py')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()
