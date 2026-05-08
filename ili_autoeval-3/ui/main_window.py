"""
ui/main_window.py — Root Tkinter window for ILI-AutoEval.
Manages CSV loading, run creation, and Phase 1/2 orchestration.
"""

from __future__ import annotations

import pathlib
import shutil
import sys
import threading
import tkinter as tk
import traceback
import uuid
from tkinter import filedialog, messagebox, ttk
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import (
    COL_LOG_DIST, COL_TYPE, COL_LENGTH, COL_WT_A, COL_WT_C,
    COL_WT_ID, COL_MAG, COL_VEL, COL_LRC,
    RAW_DIR, MODELS_DIR,
)
from ui.widgets import StatusBar
from ui.tab_phase1 import Phase1Tab
from ui.tab_phase2 import Phase2Tab

_REQUIRED_COLS = [COL_LOG_DIST, COL_TYPE, COL_LENGTH, COL_WT_A,
                  COL_WT_C, COL_WT_ID, COL_MAG, COL_VEL, COL_LRC]


class MainWindow:
    """Root application window."""

    MIN_WIDTH = 1200
    MIN_HEIGHT = 700

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title('ILI-AutoEval — MFL Reference Validation & WT Assignment')
        self.root.minsize(self.MIN_WIDTH, self.MIN_HEIGHT)
        self.root.geometry(f'{self.MIN_WIDTH}x{self.MIN_HEIGHT}')

        self.run_id: str | None = None
        self.df = None
        self.normalised_df = None   # set after Phase 1 normalisation
        self.corrected_df = None    # set after Phase 2 corrections (preferred for plotting)

        self._build_ui()
        self.root.mainloop()

    # ── Build UI ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # ── Top bar ──────────────────────────────────────────────────
        top = ttk.Frame(self.root, padding=4)
        top.pack(fill=tk.X, side=tk.TOP)

        ttk.Button(top, text='Load CSV', command=self._load_csv).pack(side=tk.LEFT, padx=4)

        ttk.Label(top, text='Engineer ID:').pack(side=tk.LEFT, padx=(12, 2))
        self.engineer_id = tk.StringVar(value='')
        ttk.Entry(top, textvariable=self.engineer_id, width=16).pack(side=tk.LEFT)

        ttk.Label(top, text='Run:').pack(side=tk.LEFT, padx=(12, 2))
        self.run_id_var = tk.StringVar(value='—')
        ttk.Label(top, textvariable=self.run_id_var, width=12).pack(side=tk.LEFT)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Button(top, text='View Data', command=self._open_plot_window).pack(side=tk.LEFT, padx=4)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        self.file_label = ttk.Label(top, text='No file loaded', foreground='gray')
        self.file_label.pack(side=tk.LEFT)

        # ── Notebook ─────────────────────────────────────────────────
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.tab1 = Phase1Tab(self.notebook, app=self)
        self.notebook.add(self.tab1.frame, text='Phase 1 — Reference Validation')

        self.tab2 = Phase2Tab(self.notebook, app=self)
        self.notebook.add(self.tab2.frame, text='Phase 2 — WT Assignment')

        # Phase 2 starts disabled
        self.notebook.tab(1, state='disabled')

        # ── Status bar ───────────────────────────────────────────────
        self.status_bar = StatusBar(self.root)

    # ── CSV loading ───────────────────────────────────────────────────

    def _load_csv(self) -> None:
        import pandas as pd
        path = filedialog.askopenfilename(filetypes=[('CSV', '*.csv')])
        if not path:
            return

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            messagebox.showerror('Load Error', f'Could not read CSV:\n{exc}')
            return

        # Validate required columns
        missing = [c for c in _REQUIRED_COLS if c not in df.columns]

        self.run_id = uuid.uuid4().hex[:8]
        self.run_id_var.set(self.run_id)
        self.df = df

        # Save copy to data/raw/
        raw_dir = pathlib.Path(RAW_DIR)
        raw_dir.mkdir(parents=True, exist_ok=True)
        dest = raw_dir / pathlib.Path(path).name
        shutil.copy2(path, dest)

        # Create run record
        from db.database import create_run
        create_run(
            run_id=self.run_id,
            filename=pathlib.Path(path).name,
            engineer_id=self.engineer_id.get(),
            row_count=len(df),
        )

        # Report
        col_status = 'All required columns present.' if not missing else \
            f'Missing columns: {", ".join(missing)}'
        msg = (
            f"File: {pathlib.Path(path).name}\n"
            f"Rows: {len(df):,}\n"
            f"Columns: {len(df.columns)}\n"
            f"Run ID: {self.run_id}\n\n"
            f"{col_status}"
        )
        if missing:
            messagebox.showwarning('Column Validation', msg)
        else:
            messagebox.showinfo('File Loaded', msg)

        self.file_label.config(text=f"{pathlib.Path(path).name}  ({len(df):,} rows)",
                                foreground='black')
        self.status_bar.set(f"Loaded: {pathlib.Path(path).name} — {len(df):,} rows")

    # ── Phase 1 ───────────────────────────────────────────────────────

    def run_phase1(self) -> None:
        if self.df is None:
            messagebox.showwarning('No data', 'Load a CSV file first.')
            return
        threading.Thread(target=self._phase1_worker, daemon=True).start()

    def _phase1_worker(self) -> None:
        try:
            import pandas as pd
            import numpy as np
            from pipeline.phase1 import calibrate, classifier, rules
            from pipeline.phase2.correction import load_phase1_corrected_types, apply_cased_sleeved_flags
            from db.database import save_phase1_flags, get_phase1_review_queue

            df = self.df.copy()

            # Normalise column names to internal names
            df = self._normalise_df(df)
            self.normalised_df = df.copy()  # store for View Data before Phase 2

            # Cased/sleeved flags needed for calibration
            df = apply_cased_sleeved_flags(df)

            # Phase 1 calibration
            self.root.after(0, lambda: self.status_bar.set('Phase 1: calibrating thresholds…'))
            thresholds = calibrate.run_all_calibrations(df)

            # Classifier (train if model missing)
            model_path = pathlib.Path(MODELS_DIR) / 'rf_phase1_classifier.pkl'
            self.root.after(0, lambda: self.status_bar.set('Phase 1: running classifier…'))
            if model_path.exists():
                conf_thr = float(thresholds.get('classifier_conf_threshold', 0.70))
                df = classifier.predict_component_types(df, conf_thr)
            else:
                # Run rules first to get pseudo-labels, then train
                df_rules_tmp = rules.run_all_rules(df, thresholds)
                df['rule_ids'] = df_rules_tmp['rule_ids']
                classifier.train_component_classifier(df)
                conf_thr = float(thresholds.get('classifier_conf_threshold', 0.70))
                df = classifier.predict_component_types(df, conf_thr)

            # Rules
            self.root.after(0, lambda: self.status_bar.set('Phase 1: running rules…'))
            df = rules.run_all_rules(df, thresholds)

            # Explanations
            flagged = df[df['flag_phase1'] == 1].copy()
            explanations = []
            for _, row in flagged.iterrows():
                row_d = row.to_dict()
                exp = rules.generate_phase1_explanation(row_d, thresholds)
                explanations.append(exp)
            flagged['explanation'] = explanations

            # Save to DB
            flags_list = []
            for _, row in flagged.iterrows():
                flags_list.append({
                    'log_dist_ft': float(row.get('log_dist_ft', row.get('Log Dist', 0))),
                    'component_type': str(row.get('Type', '')),
                    'pipe_length_ft': float(row.get('pipe_length_ft', row.get('pipe length', 0))),
                    'mag_value': float(row.get('MAG', 0)),
                    'wt_a_in': float(row.get('WT_A_in', row.get('WT_A', 0))),
                    'rule_ids': str(row.get('rule_ids', '')),
                    'rule_descs': str(row.get('rule_descs', '')),
                    'severity': str(row.get('severity', '')),
                    'predicted_type': str(row.get('predicted_type', '')),
                    'classifier_conf': float(row.get('classifier_conf', 0)),
                    'explanation': str(row.get('explanation', '')),
                    'classifier_disagrees': int(row.get('classifier_disagrees', 0)),
                })

            save_phase1_flags(self.run_id, flags_list)
            queue = get_phase1_review_queue(self.run_id)

            print(f'\nPhase 1 flagged {len(flags_list)} components.')
            for rid in ['R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07']:
                cnt = sum(1 for f in flags_list if rid in f.get('rule_ids', ''))
                if cnt:
                    print(f'  {rid}: {cnt} flags')

            self.root.after(0, lambda: self._phase1_done(queue, thresholds))

        except Exception as exc:
            tb = traceback.format_exc()
            self.root.after(0, lambda: messagebox.showerror('Phase 1 Error', f'{exc}\n\n{tb[:500]}'))
            self.root.after(0, lambda: self.tab1.run_btn.state(['!disabled']))
            self.root.after(0, lambda: self.tab1.progress.stop('Phase 1 failed.'))

    def _phase1_done(self, queue: list, thresholds: dict) -> None:
        self.tab1.phase1_complete(queue, thresholds)
        self.status_bar.set(f'Phase 1 complete — {len(queue)} flagged components.')
        self.check_phase_lock()

    # ── Phase 2 ───────────────────────────────────────────────────────

    def run_phase2(self) -> None:
        if self.df is None:
            return
        threading.Thread(target=self._phase2_worker, daemon=True).start()

    def _phase2_worker(self) -> None:
        try:
            import pandas as pd
            from pipeline.phase2 import correction, features, cleanlab_check, model, hmm_smoother
            from db.database import (
                save_phase2_predictions, save_label_issues,
                get_phase2_review_queue,
            )

            # Check model files
            pipe_model = pathlib.Path(MODELS_DIR) / 'xgb_pipe.pkl'
            if not pipe_model.exists():
                raise FileNotFoundError(
                    'Phase 2 models not found. Run:\n'
                    'python train_phase2.py --input data/raw/sample_pipeline.csv'
                )

            df = self.df.copy()
            df = self._normalise_df(df)

            self.root.after(0, lambda: self.status_bar.set('Phase 2: applying Phase 1 corrections…'))
            df = correction.load_phase1_corrected_types(self.run_id, df)
            df = correction.apply_all_corrections(df)
            self.corrected_df = df.copy()  # full corrected df (all types) for View Data

            self.root.after(0, lambda: self.status_bar.set('Phase 2: building features…'))
            feat_matrix = features.build_feature_matrix(df)

            self.root.after(0, lambda: self.status_bar.set('Phase 2: running Cleanlab…'))
            feat_matrix = cleanlab_check.run_cleanlab(feat_matrix)

            # Save label issues
            cl_threshold = 0.30
            issues_df = feat_matrix[feat_matrix['cleanlab_confidence'] < cl_threshold]
            issues_list = [
                {
                    'log_dist_ft': float(r['log_dist_ft']),
                    'wt_a_in': float(r['WT_A_in']),
                    'cleanlab_confidence': float(r['cleanlab_confidence']),
                }
                for _, r in issues_df.iterrows()
            ]
            save_label_issues(self.run_id, issues_list)

            self.root.after(0, lambda: self.status_bar.set('Phase 2: predicting…'))
            feat_matrix = model.predict(df, feat_matrix)

            self.root.after(0, lambda: self.status_bar.set('Phase 2: HMM smoothing…'))
            feat_matrix = hmm_smoother.apply_hmm(feat_matrix)

            # Generate explanations for flagged rows
            self.root.after(0, lambda: self.status_bar.set('Phase 2: generating explanations…'))
            explanations = {}
            for _, row in feat_matrix[feat_matrix.get('flag_for_review', 0) == 1].iterrows():
                row_d = row.to_dict()
                explanations[float(row_d.get('log_dist_ft', 0))] = model.generate_explanation(row_d)

            # Build predictions list for DB
            preds_list = []
            for _, row in feat_matrix.iterrows():
                ld = float(row.get('log_dist_ft', 0))
                preds_list.append({
                    'log_dist_ft': ld,
                    'component_type': str(row.get('Type', row.get('component_class', ''))),
                    'component_class': str(row.get('component_class', '')),
                    'wt_a_in': float(row.get('WT_A_in', 0)),
                    'wt_predicted_in': float(row.get('wt_predicted_in', row.get('WT_A_in', 0))),
                    'wt_smoothed_in': float(row.get('wt_smoothed_in', row.get('wt_predicted_in', 0))),
                    'confidence': float(row.get('confidence', 0.5)),
                    'hmm_corrected': int(row.get('hmm_corrected', 0)),
                    'velocity_excursion': int(row.get('velocity_excursion', 0)),
                    'lrc_excursion': int(row.get('lrc_excursion', 0)),
                    'mag_unreliable': int(row.get('mag_unreliable', 0)),
                    'flag_for_review': int(row.get('flag_for_review', 0)),
                    'flag_reason': str(row.get('flag_reason', '')),
                    'explanation': explanations.get(ld, ''),
                    'shap_top3': str(row.get('shap_top3', '[]')),
                    # Extra fields for display
                    'MAG_corr': float(row.get('MAG_corr', 0)),
                    'wt_c_in': float(row.get('WT_C_in', 0)),
                    'wt_id_corr_in': float(row.get('WT_ID_corr_in', 0)),
                    'vel_fps': float(row.get('vel_fps', 0)),
                    'LRC_in': float(row.get('LRC_in', 0)),
                    'neighbor_WT_A_mode': float(row.get('neighbor_WT_A_mode', 0)),
                })

            save_phase2_predictions(self.run_id, preds_list)
            queue = get_phase2_review_queue(self.run_id)

            print(f'\nPhase 2 predictions: {len(preds_list)} components.')
            flagged = sum(1 for p in preds_list if p['flag_for_review'])
            print(f'  Flagged for review: {flagged}')

            self.root.after(0, lambda: self._phase2_done(queue, preds_list, issues_list))

        except FileNotFoundError as exc:
            self.root.after(0, lambda: messagebox.showerror('Models Missing', str(exc)))
            self.root.after(0, lambda: self.tab2.run_btn.state(['!disabled']))
            self.root.after(0, lambda: self.tab2.progress.stop('Phase 2 failed.'))
        except Exception as exc:
            tb = traceback.format_exc()
            self.root.after(0, lambda: messagebox.showerror('Phase 2 Error', f'{exc}\n\n{tb[:500]}'))
            self.root.after(0, lambda: self.tab2.run_btn.state(['!disabled']))
            self.root.after(0, lambda: self.tab2.progress.stop('Phase 2 failed.'))

    def _phase2_done(self, queue: list, all_predictions: list, issues: list) -> None:
        self.tab2.phase2_complete(queue, all_predictions, issues)
        self.status_bar.set(f'Phase 2 complete — {len(queue)} flagged for review.')

    # ── Phase lock ────────────────────────────────────────────────────

    def check_phase_lock(self) -> None:
        if self.run_id is None:
            return
        from db.database import get_phase1_pending_count
        pending = get_phase1_pending_count(self.run_id)
        if pending == 0:
            self.notebook.tab(1, state='normal')
            self.tab2.set_locked(0)
        else:
            self.notebook.tab(1, state='disabled')
            self.tab2.set_locked(pending)

    # ── View Data window ──────────────────────────────────────────────

    def _open_plot_window(self) -> None:
        if self.df is None:
            messagebox.showinfo('No data', 'Load a CSV file first.')
            return

        # Always start from the full CSV (all component types, all rows).
        # normalised_df carries internal column aliases; fall back to on-the-fly normalise.
        base_df = (self.normalised_df if self.normalised_df is not None
                   else self._normalise_df(self.df.copy()))

        # Supplement with Phase-2 corrected columns where available,
        # keeping all rows (corrected_df has the same row count as base_df).
        if self.corrected_df is not None and len(self.corrected_df) == len(base_df):
            corr_cols = [
                'MAG_corr', 'vel_fps', 'WT_ID_corr_in',
                'velocity_excursion', 'lrc_excursion', 'lrc_high',
                'mag_unreliable', 'is_cased', 'is_sleeved',
            ]
            for col in corr_cols:
                if col in self.corrected_df.columns:
                    base_df[col] = self.corrected_df[col].values
            # Apply Phase-1 type corrections (e.g. reclassified TEE → PIPE)
            base_df['Type'] = self.corrected_df['Type'].values

        from ui.plot_window import PlotWindow
        title = f'Data Explorer — Run {self.run_id}' if self.run_id else 'Data Explorer'
        PlotWindow(self.root, base_df, title=title)

    # ── Helpers ───────────────────────────────────────────────────────

    def _normalise_df(self, df):
        """Add internal snake_case columns alongside CSV columns."""
        import numpy as np

        col_map = {
            COL_LOG_DIST: 'log_dist_ft',
            COL_LENGTH: 'pipe_length_ft',
            COL_WT_A: 'WT_A_in',
            COL_WT_C: 'WT_C_in',
            COL_WT_ID: 'WT_ID_in',
            COL_LRC: 'LRC_in',
        }
        for src, dst in col_map.items():
            if src in df.columns and dst not in df.columns:
                df[dst] = df[src]

        # Assign component_class
        from config import PIPE_EQUIVALENT_TYPES, BEND_EQUIVALENT_TYPES, EXCLUDE_FROM_PHASE2
        def _cls(t):
            if t in PIPE_EQUIVALENT_TYPES:
                return 'PIPE'
            if t in BEND_EQUIVALENT_TYPES:
                return 'BEND'
            return 'EXCLUDE'
        df['component_class'] = df[COL_TYPE].map(_cls)

        return df
