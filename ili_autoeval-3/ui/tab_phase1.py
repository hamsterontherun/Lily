"""
ui/tab_phase1.py — Phase 1 Reference Validation tab.
"""

from __future__ import annotations

import pathlib
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Any, Callable

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import WT_CLASSES_IN
from ui.widgets import FilteredTreeview, ShapBarChart, ProgressBar


_TYPE_OPTIONS = ['PIPE', 'BEND', 'TEE', 'TAP', 'VALVE', 'FLANGE']


class Phase1Tab:
    """
    Phase 1 — Reference Validation tab.

    Sections:
      1. Summary bar
      2. Calibration info panel (collapsible)
      3. Flagged components table
      4. Decision panel (right pane)
      5. Results sub-tab
    """

    def __init__(self, parent: ttk.Notebook, app: Any) -> None:
        self.app = app
        self.run_id: str | None = None
        self._queue: list[dict] = []
        self._selected_row: dict | None = None

        self.frame = ttk.Frame(parent)
        self._build_ui()

    # ── Build UI ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # Top controls
        ctrl = ttk.Frame(self.frame)
        ctrl.pack(fill=tk.X, padx=6, pady=4)

        self.run_btn = ttk.Button(ctrl, text='Run Phase 1', command=self._on_run)
        self.run_btn.pack(side=tk.LEFT)

        self.progress = ProgressBar(ctrl)
        self.progress.frame.pack(side=tk.LEFT, padx=8)

        # Summary bar
        self.summary_frame = ttk.LabelFrame(self.frame, text='Summary', padding=4)
        self.summary_frame.pack(fill=tk.X, padx=6, pady=2)
        self.summary_vars: dict[str, tk.StringVar] = {}
        for label in ['Total', 'Errors', 'Warnings', 'Classifier Disagree', 'Pending']:
            var = tk.StringVar(value=f'{label}: —')
            self.summary_vars[label] = var
            ttk.Label(self.summary_frame, textvariable=var).pack(side=tk.LEFT, padx=8)

        # Calibration info panel (collapsible)
        self._calib_expanded = tk.BooleanVar(value=False)
        calib_header = ttk.Frame(self.frame)
        calib_header.pack(fill=tk.X, padx=6)
        self.calib_toggle = ttk.Checkbutton(
            calib_header, text='▶ Calibration Thresholds (click to expand)',
            variable=self._calib_expanded, command=self._toggle_calib
        )
        self.calib_toggle.pack(side=tk.LEFT)
        self.calib_panel = ttk.Frame(self.frame)
        self._calib_tree: ttk.Treeview | None = None

        # Main paned window: table left, decision right
        paned = ttk.PanedWindow(self.frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        # Left: treeview + sub-tabs
        left = ttk.Frame(paned)
        paned.add(left, weight=3)

        nb = ttk.Notebook(left)
        nb.pack(fill=tk.BOTH, expand=True)

        # Sub-tab: Flagged
        flagged_tab = ttk.Frame(nb)
        nb.add(flagged_tab, text='Flagged Components')

        filter_options = ['All', 'Errors', 'Warnings', 'R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07']
        cols = ['Log Dist (ft)', 'Type', 'Length (ft)', 'MAG (kA/m)', 'WT (in)', 'Rules', 'Severity']
        self.tree = FilteredTreeview(
            flagged_tab, columns=cols,
            filter_options=filter_options,
            on_select=self._on_row_select,
        )
        self.tree.frame.pack(fill=tk.BOTH, expand=True)

        # Sub-tab: Results
        results_tab = ttk.Frame(nb)
        nb.add(results_tab, text='Results')
        self._build_results_tab(results_tab)

        # Right: decision panel
        right = ttk.Frame(paned)
        paned.add(right, weight=2)
        self._build_decision_panel(right)

    def _build_decision_panel(self, parent: tk.Widget) -> None:
        panel = ttk.LabelFrame(parent, text='Decision Panel', padding=6)
        panel.pack(fill=tk.BOTH, expand=True)

        # Explanation
        ttk.Label(panel, text='Explanation:', font=('TkDefaultFont', 9, 'bold')).pack(anchor=tk.W)
        self.explanation_var = tk.StringVar(value='Select a row to review.')
        ttk.Label(panel, textvariable=self.explanation_var,
                  wraplength=380, justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 6))

        # Feature table
        feat_frame = ttk.LabelFrame(panel, text='Component Values', padding=4)
        feat_frame.pack(fill=tk.X, pady=(0, 6))
        self._feat_labels: dict[str, ttk.Label] = {}
        for field in ['Log Dist (ft)', 'Length (ft)', 'MAG (kA/m)', 'WT_A (in)', 'vel (ft/s)', 'LRC (in)']:
            row_f = ttk.Frame(feat_frame)
            row_f.pack(fill=tk.X)
            ttk.Label(row_f, text=f"{field}:", width=18, anchor=tk.W).pack(side=tk.LEFT)
            lbl = ttk.Label(row_f, text='—', anchor=tk.W)
            lbl.pack(side=tk.LEFT)
            self._feat_labels[field] = lbl

        # Classifier row
        self.clf_frame = ttk.Frame(panel)
        self.clf_frame.pack(fill=tk.X, pady=(0, 4))
        self.clf_var = tk.StringVar(value='')
        self.clf_label = ttk.Label(self.clf_frame, textvariable=self.clf_var,
                                   foreground='#8B4513')
        self.clf_label.pack(anchor=tk.W)

        # Decision radio buttons
        radio_frame = ttk.LabelFrame(panel, text='Decision', padding=4)
        radio_frame.pack(fill=tk.X, pady=(0, 6))
        self.decision_var = tk.StringVar(value='confirm_original')
        options = [
            ('Confirm Original', 'confirm_original'),
            ('Reclassify', 'reclassify'),
            ('Mark for Manual Check', 'manual_check'),
        ]
        for text, val in options:
            ttk.Radiobutton(radio_frame, text=text, variable=self.decision_var,
                            value=val, command=self._on_decision_change).pack(side=tk.LEFT, padx=4)

        # Reclassify dropdown
        self.reclassify_frame = ttk.Frame(panel)
        self.reclassify_frame.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(self.reclassify_frame, text='New type:').pack(side=tk.LEFT)
        self.reclassify_var = tk.StringVar(value='PIPE')
        self.reclassify_cb = ttk.Combobox(
            self.reclassify_frame, textvariable=self.reclassify_var,
            values=_TYPE_OPTIONS, width=12, state='readonly'
        )
        self.reclassify_cb.pack(side=tk.LEFT, padx=4)
        self.reclassify_frame.pack_forget()

        # Notes
        notes_frame = ttk.Frame(panel)
        notes_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(notes_frame, text='Notes:').pack(side=tk.LEFT)
        self.notes_entry = ttk.Entry(notes_frame, width=35)
        self.notes_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        # Save button
        self.save_btn = ttk.Button(panel, text='Save Decision', command=self._save_decision)
        self.save_btn.pack(anchor=tk.E)
        self.save_btn.state(['disabled'])

    def _build_results_tab(self, parent: tk.Widget) -> None:
        ttk.Button(parent, text='Download CSV', command=self._download_csv).pack(
            anchor=tk.NE, padx=4, pady=4)
        cols = ['Log Dist (ft)', 'Type', 'Length (ft)', 'MAG (kA/m)',
                'WT (in)', 'Rules', 'Severity', 'Decision', 'Final Type', 'Notes']
        self.results_tree = ttk.Treeview(parent, columns=cols, show='headings', height=15)
        for col in cols:
            self.results_tree.heading(col, text=col, anchor=tk.W)
            self.results_tree.column(col, width=100, minwidth=60, anchor=tk.W)
        vsb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_tree.pack(fill=tk.BOTH, expand=True)

    # ── Toggle calibration panel ──────────────────────────────────────

    def _toggle_calib(self) -> None:
        if self._calib_expanded.get():
            self.calib_panel.pack(fill=tk.X, padx=6, pady=2)
            self.calib_toggle.config(text='▼ Calibration Thresholds (click to collapse)')
        else:
            self.calib_panel.pack_forget()
            self.calib_toggle.config(text='▶ Calibration Thresholds (click to expand)')

    def load_calibration(self, thresholds: dict) -> None:
        """Populate calibration table from thresholds dict."""
        for w in self.calib_panel.winfo_children():
            w.destroy()

        cols = ['Rule', 'WT Group', 'Threshold', 'Method']
        tree = ttk.Treeview(self.calib_panel, columns=cols, show='headings', height=6)
        for col in cols:
            tree.heading(col, text=col, anchor=tk.W)
            tree.column(col, width=130, anchor=tk.W)

        notes = thresholds.get('calibration_notes', {})

        jl = thresholds.get('joint_length_upper_fence_ft', {})
        for key, val in jl.items():
            wt_grp = key.replace('PIPE_', '')
            method = notes.get(f'joint_length_{key}', 'Tukey far fence')
            tree.insert('', tk.END, values=('R01 Joint Length', wt_grp, f'{val:.2f} ft', method))

        mag = thresholds.get('mag_tee_threshold_kam', {})
        for key, val in mag.items():
            method = notes.get(f'mag_threshold_{key}', 'GMM/mu+sigma')
            tree.insert('', tk.END, values=('R02 MAG Tee', f'{key} in', f'{val:.2f} kA/m', method))

        clf_thr = thresholds.get('classifier_conf_threshold', 0.70)
        tree.insert('', tk.END, values=('Classifier', 'All types', f'{clf_thr:.2f}', 'PR calibration'))

        vsb = ttk.Scrollbar(self.calib_panel, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(fill=tk.X)
        self._calib_tree = tree

    # ── Run Phase 1 ───────────────────────────────────────────────────

    def _on_run(self) -> None:
        if self.app.run_id is None:
            messagebox.showwarning('No file', 'Load a CSV file first.')
            return
        self.run_btn.state(['disabled'])
        self.progress.start('Running Phase 1…')
        self.app.run_phase1()

    def phase1_complete(self, queue: list[dict], thresholds: dict) -> None:
        """Called from main_window after Phase 1 completes."""
        self._queue = queue
        self.run_id = self.app.run_id
        self.progress.stop('Phase 1 complete.')
        self.run_btn.state(['!disabled'])
        self._refresh_summary()
        self._load_table(queue)
        self.load_calibration(thresholds)
        self._populate_results()

    def _refresh_summary(self) -> None:
        from db.database import get_phase1_pending_count
        total = len(self._queue)
        errors = sum(1 for r in self._queue if r.get('severity') == 'error')
        warnings = sum(1 for r in self._queue if r.get('severity') == 'warning')
        clf_dis = sum(1 for r in self._queue if r.get('classifier_disagrees', 0))
        pending = get_phase1_pending_count(self.app.run_id) if self.app.run_id else 0
        self.summary_vars['Total'].set(f'Total: {total}')
        self.summary_vars['Errors'].set(f'Errors: {errors}')
        self.summary_vars['Warnings'].set(f'Warnings: {warnings}')
        self.summary_vars['Classifier Disagree'].set(f'Classifier Disagree: {clf_dis}')
        self.summary_vars['Pending'].set(f'Pending: {pending}')

    def _load_table(self, queue: list[dict]) -> None:
        rows = []
        for r in queue:
            rows.append({
                'log_dist_ft': r.get('log_dist_ft', 0),
                'Log Dist (ft)': f"{r.get('log_dist_ft', 0):.1f}",
                'Type': r.get('component_type', ''),
                'Length (ft)': f"{r.get('pipe_length_ft', 0):.1f}",
                'MAG (kA/m)': f"{r.get('mag_value', 0):.1f}",
                'WT (in)': f"{r.get('wt_a_in', 0):.3f}",
                'Rules': r.get('rule_ids', ''),
                'Severity': r.get('severity', ''),
                'severity': r.get('severity', ''),
                'rule_ids': r.get('rule_ids', ''),
                'decision': r.get('decision', ''),
                'classifier_disagrees': r.get('classifier_disagrees', 0),
                '_raw': r,
            })
        self.tree.load_rows(rows)

    def _on_row_select(self, row: dict) -> None:
        raw = row.get('_raw', row)
        self._selected_row = raw
        self._populate_decision_panel(raw)

    def _populate_decision_panel(self, row: dict) -> None:
        expl = row.get('explanation', '')
        self.explanation_var.set(expl or 'No explanation available.')

        self._feat_labels['Log Dist (ft)'].config(text=f"{row.get('log_dist_ft', 0):.1f} ft")
        self._feat_labels['Length (ft)'].config(text=f"{row.get('pipe_length_ft', 0):.1f} ft")
        self._feat_labels['MAG (kA/m)'].config(text=f"{row.get('mag_value', 0):.1f} kA/m")
        self._feat_labels['WT_A (in)'].config(text=f"{row.get('wt_a_in', 0):.3f} in")
        # vel and LRC not stored in flag table directly — show blanks
        self._feat_labels['vel (ft/s)'].config(text='—')
        self._feat_labels['LRC (in)'].config(text='—')

        clf_dis = row.get('classifier_disagrees', 0)
        if clf_dis:
            self.clf_var.set(
                f"RF predicts: {row.get('predicted_type', '?')} "
                f"({row.get('classifier_conf', 0):.0%})"
            )
        else:
            self.clf_var.set('')

        self.decision_var.set('confirm_original')
        self.notes_entry.delete(0, tk.END)
        self.save_btn.state(['!disabled'])
        self._on_decision_change()

    def _on_decision_change(self) -> None:
        if self.decision_var.get() == 'reclassify':
            self.reclassify_frame.pack(fill=tk.X, pady=(0, 4))
        else:
            self.reclassify_frame.pack_forget()

    def _save_decision(self) -> None:
        if self._selected_row is None:
            return
        from db.database import save_phase1_decision
        row = self._selected_row
        decision = self.decision_var.get()
        notes = self.notes_entry.get().strip()
        engineer_id = self.app.engineer_id.get()

        if decision == 'reclassify':
            type_final = self.reclassify_var.get()
        elif decision == 'confirm_original':
            type_final = row.get('component_type', '')
        else:
            type_final = row.get('component_type', '')

        save_phase1_decision(
            run_id=self.app.run_id,
            log_dist_ft=float(row.get('log_dist_ft', 0)),
            type_original=row.get('component_type', ''),
            type_final=type_final,
            decision=decision,
            engineer_note=notes,
            engineer_id=engineer_id,
        )

        self.tree.mark_decided(float(row.get('log_dist_ft', 0)))
        self._selected_row = None
        self.explanation_var.set('Decision saved.')
        self.save_btn.state(['disabled'])
        self._refresh_summary()
        self.app.check_phase_lock()

    def _populate_results(self) -> None:
        self.results_tree.delete(*self.results_tree.get_children())
        for row in self._queue:
            vals = (
                f"{row.get('log_dist_ft', 0):.1f}",
                row.get('component_type', ''),
                f"{row.get('pipe_length_ft', 0):.1f}",
                f"{row.get('mag_value', 0):.1f}",
                f"{row.get('wt_a_in', 0):.3f}",
                row.get('rule_ids', ''),
                row.get('severity', ''),
                row.get('decision', ''),
                row.get('type_final', ''),
                row.get('engineer_note', ''),
            )
            self.results_tree.insert('', tk.END, values=vals)

    def _download_csv(self) -> None:
        import csv
        path = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV', '*.csv')],
            initialfile='phase1_results.csv',
        )
        if not path:
            return
        cols = ['Log Dist (ft)', 'Type', 'Length (ft)', 'MAG (kA/m)',
                'WT (in)', 'Rules', 'Severity', 'Decision', 'Final Type', 'Notes']
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for item in self.results_tree.get_children():
                w.writerow(self.results_tree.item(item, 'values'))
        messagebox.showinfo('Download', f'Saved to {path}')
