"""
ui/tab_phase2.py — Phase 2 Wall Thickness Assignment tab.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Any, Callable

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import WT_CLASSES_IN
from ui.widgets import FilteredTreeview, ShapBarChart, ProgressBar


class Phase2Tab:
    """
    Phase 2 — Wall Thickness Assignment tab.

    Sections:
      1. Summary bar
      2. Review queue table
      3. Decision panel
      4. Label issues sub-tab
      5. Results sub-tab
    """

    def __init__(self, parent: ttk.Notebook, app: Any) -> None:
        self.app = app
        self._queue: list[dict] = []
        self._selected_row: dict | None = None
        self._all_predictions: list[dict] = []
        self._label_issues: list[dict] = []
        self._reviewed_count = 0

        self.frame = ttk.Frame(parent)
        self._build_ui()

    # ── Build UI ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # Top controls
        ctrl = ttk.Frame(self.frame)
        ctrl.pack(fill=tk.X, padx=6, pady=4)

        self.run_btn = ttk.Button(ctrl, text='Run Phase 2', command=self._on_run)
        self.run_btn.pack(side=tk.LEFT)

        self.progress = ProgressBar(ctrl)
        self.progress.frame.pack(side=tk.LEFT, padx=8)

        self.lock_label = ttk.Label(ctrl, text='', foreground='red')
        self.lock_label.pack(side=tk.LEFT, padx=8)

        # Summary bar
        self.summary_frame = ttk.LabelFrame(self.frame, text='Summary', padding=4)
        self.summary_frame.pack(fill=tk.X, padx=6, pady=2)
        self.summary_vars: dict[str, tk.StringVar] = {}
        for label in ['Total', 'Flagged', 'Auto-assigned', 'Speed Exc.', 'LRC Exc.', 'Pending']:
            var = tk.StringVar(value=f'{label}: —')
            self.summary_vars[label] = var
            ttk.Label(self.summary_frame, textvariable=var).pack(side=tk.LEFT, padx=6)

        # Notebook: Review / Label Issues / Results
        nb = ttk.Notebook(self.frame)
        nb.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        # Tab 1: Review queue
        review_tab = ttk.Frame(nb)
        nb.add(review_tab, text='Review Queue')
        self._build_review_tab(review_tab)

        # Tab 2: Label issues
        issues_tab = ttk.Frame(nb)
        nb.add(issues_tab, text='Label Issues')
        self._build_issues_tab(issues_tab)

        # Tab 3: Results
        results_tab = ttk.Frame(nb)
        nb.add(results_tab, text='Results')
        self._build_results_tab(results_tab)

    def _build_review_tab(self, parent: tk.Widget) -> None:
        paned = ttk.PanedWindow(parent, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # Left: treeview
        left = ttk.Frame(paned)
        paned.add(left, weight=3)

        # Progress label
        self.progress_label = ttk.Label(left, text='0 of 0 reviewed')
        self.progress_label.pack(anchor=tk.W, padx=4)

        filter_opts = ['All', 'Low Confidence', 'Speed Excursion', 'LRC Excursion', 'HMM Corrected']
        cols = ['Log Dist (ft)', 'Type', 'WT Assigned (in)', 'WT Predicted (in)',
                'Confidence', 'Flag Reason']
        self.tree = FilteredTreeview(
            left, columns=cols,
            filter_options=filter_opts,
            on_select=self._on_row_select,
        )
        self.tree.frame.pack(fill=tk.BOTH, expand=True)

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
        feat_frame = ttk.LabelFrame(panel, text='Feature Values', padding=4)
        feat_frame.pack(fill=tk.X, pady=(0, 6))
        self._feat_labels: dict[str, ttk.Label] = {}
        fields = [
            'MAG_corr (kA/m)', 'WT_C (in)', 'WT_ID_corr (in)',
            'vel (ft/s)', 'LRC (in)', 'Neighbor WT mode (in)',
        ]
        for field in fields:
            row_f = ttk.Frame(feat_frame)
            row_f.pack(fill=tk.X)
            ttk.Label(row_f, text=f"{field}:", width=20, anchor=tk.W).pack(side=tk.LEFT)
            lbl = ttk.Label(row_f, text='—', anchor=tk.W)
            lbl.pack(side=tk.LEFT)
            self._feat_labels[field] = lbl

        # SHAP chart
        shap_frame = ttk.LabelFrame(panel, text='SHAP Top Features', padding=4)
        shap_frame.pack(fill=tk.X, pady=(0, 6))
        self.shap_chart = ShapBarChart(shap_frame)

        # Decision radio buttons
        radio_frame = ttk.LabelFrame(panel, text='Decision', padding=4)
        radio_frame.pack(fill=tk.X, pady=(0, 6))
        self.decision_var = tk.StringVar(value='confirm_wt_a')
        options = [
            ('Confirm WT_A', 'confirm_wt_a'),
            ('Accept Model', 'accept_model'),
            ('Manual Override', 'manual_override'),
            ('Exclude', 'exclude'),
        ]
        for text, val in options:
            ttk.Radiobutton(radio_frame, text=text, variable=self.decision_var,
                            value=val, command=self._on_decision_change).pack(
                side=tk.LEFT, padx=4)

        # Manual override
        self.override_frame = ttk.Frame(panel)
        self.override_frame.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(self.override_frame, text='Override WT (in):').pack(side=tk.LEFT)
        self.override_entry = ttk.Entry(self.override_frame, width=8)
        self.override_entry.pack(side=tk.LEFT, padx=4)
        self.override_cb_var = tk.StringVar()
        override_cb = ttk.Combobox(
            self.override_frame, textvariable=self.override_cb_var,
            values=[str(w) for w in WT_CLASSES_IN], width=8, state='readonly'
        )
        override_cb.pack(side=tk.LEFT, padx=2)
        override_cb.bind('<<ComboboxSelected>>',
                         lambda e: self.override_entry.delete(0, tk.END) or
                         self.override_entry.insert(0, self.override_cb_var.get()))
        self.override_frame.pack_forget()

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

    def _build_issues_tab(self, parent: tk.Widget) -> None:
        ttk.Label(parent, text='Cleanlab-flagged components (possible mislabeled WT_A):',
                  font=('TkDefaultFont', 9, 'bold')).pack(anchor=tk.W, padx=4, pady=4)

        cols = ['Log Dist (ft)', 'WT Assigned (in)', 'Cleanlab Confidence']
        self.issues_tree = ttk.Treeview(parent, columns=cols, show='headings', height=12)
        for col in cols:
            self.issues_tree.heading(col, text=col, anchor=tk.W)
            self.issues_tree.column(col, width=140, anchor=tk.W)
        vsb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.issues_tree.yview)
        self.issues_tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.issues_tree.pack(fill=tk.BOTH, expand=True, padx=4)

        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=4, pady=4)
        ttk.Button(btn_frame, text='Confirm Selected',
                   command=lambda: self._issue_action('confirmed')).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text='Exclude Selected',
                   command=lambda: self._issue_action('excluded')).pack(side=tk.LEFT, padx=4)

    def _build_results_tab(self, parent: tk.Widget) -> None:
        ttk.Button(parent, text='Download CSV',
                   command=self._download_csv).pack(anchor=tk.NE, padx=4, pady=4)

        cols = [
            'Log Dist (ft)', 'Type', 'WT_A (in)', 'WT Predicted (in)',
            'WT Smoothed (in)', 'WT Final (in)', 'Confidence',
            'HMM Corrected', 'Flag Reason', 'Decision', 'Engineer Note',
        ]
        self.results_tree = ttk.Treeview(parent, columns=cols, show='headings', height=14)
        self.results_tree.tag_configure('changed', background='#fff3cc')
        for col in cols:
            self.results_tree.heading(col, text=col, anchor=tk.W)
            self.results_tree.column(col, width=100, minwidth=60, anchor=tk.W)
        vsb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=vsb.set)
        hsb = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=self.results_tree.xview)
        self.results_tree.configure(xscrollcommand=hsb.set)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_tree.pack(fill=tk.BOTH, expand=True)

    # ── Run Phase 2 ───────────────────────────────────────────────────

    def set_locked(self, pending: int) -> None:
        if pending > 0:
            self.run_btn.state(['disabled'])
            self.lock_label.config(text=f'Complete Phase 1 first ({pending} decisions pending)')
        else:
            self.run_btn.state(['!disabled'])
            self.lock_label.config(text='')

    def _on_run(self) -> None:
        if self.app.run_id is None:
            messagebox.showwarning('No file', 'Load a CSV file first.')
            return
        self.run_btn.state(['disabled'])
        self.progress.start('Running Phase 2…')
        self.app.run_phase2()

    def phase2_complete(self, queue: list[dict], all_predictions: list[dict],
                        label_issues: list[dict]) -> None:
        """Called from main_window after Phase 2 completes."""
        self._queue = queue
        self._all_predictions = all_predictions
        self._label_issues = label_issues
        self._reviewed_count = 0
        self.progress.stop('Phase 2 complete.')
        self.run_btn.state(['!disabled'])
        self._refresh_summary()
        self._load_table(queue)
        self._load_issues(label_issues)
        self._populate_results(all_predictions)

    def _refresh_summary(self) -> None:
        from db.database import get_phase2_pending_count
        total = len(self._all_predictions)
        flagged = sum(1 for r in self._all_predictions if r.get('flag_for_review', 0))
        auto = total - flagged
        speed = sum(1 for r in self._all_predictions if r.get('velocity_excursion', 0))
        lrc = sum(1 for r in self._all_predictions if r.get('lrc_excursion', 0))
        pending = get_phase2_pending_count(self.app.run_id) if self.app.run_id else 0
        self.summary_vars['Total'].set(f'Total: {total}')
        self.summary_vars['Flagged'].set(f'Flagged: {flagged}')
        self.summary_vars['Auto-assigned'].set(f'Auto-assigned: {auto}')
        self.summary_vars['Speed Exc.'].set(f'Speed Exc.: {speed}')
        self.summary_vars['LRC Exc.'].set(f'LRC Exc.: {lrc}')
        self.summary_vars['Pending'].set(f'Pending: {pending}')
        total_flagged = sum(1 for r in self._all_predictions if r.get('flag_for_review', 0))
        self.progress_label.config(text=f'{self._reviewed_count} of {total_flagged} reviewed')

    def _load_table(self, queue: list[dict]) -> None:
        rows = []
        for r in queue:
            conf = float(r.get('confidence', 0))
            rows.append({
                'log_dist_ft': r.get('log_dist_ft', 0),
                'Log Dist (ft)': f"{r.get('log_dist_ft', 0):.1f}",
                'Type': r.get('component_type', ''),
                'WT Assigned (in)': f"{r.get('wt_a_in', 0):.3f}",
                'WT Predicted (in)': f"{r.get('wt_predicted_in', 0):.3f}",
                'Confidence': f"{conf:.1%}",
                'Flag Reason': r.get('flag_reason', ''),
                'confidence': conf,
                'velocity_excursion': r.get('velocity_excursion', 0),
                'lrc_excursion': r.get('lrc_excursion', 0),
                'hmm_corrected': r.get('hmm_corrected', 0),
                'decision': r.get('decision', ''),
                'wt_a_in': r.get('wt_a_in', 0),
                'wt_final': r.get('wt_final', None),
                '_raw': r,
            })
        self.tree.load_rows(rows)

    def _load_issues(self, issues: list[dict]) -> None:
        self.issues_tree.delete(*self.issues_tree.get_children())
        for item in issues:
            self.issues_tree.insert('', tk.END, values=(
                f"{item.get('log_dist_ft', 0):.1f}",
                f"{item.get('wt_a_in', 0):.3f}",
                f"{item.get('cleanlab_confidence', 0):.3f}",
            ), iid=str(item.get('log_dist_ft', id(item))))

    def _on_row_select(self, row: dict) -> None:
        raw = row.get('_raw', row)
        self._selected_row = raw
        self._populate_decision_panel(raw)

    def _populate_decision_panel(self, row: dict) -> None:
        expl = row.get('explanation', '')
        self.explanation_var.set(expl or 'No explanation available.')

        self._feat_labels['MAG_corr (kA/m)'].config(text=f"{row.get('MAG_corr', row.get('mag_value', 0)):.2f} kA/m")
        self._feat_labels['WT_C (in)'].config(text=f"{row.get('wt_c_in', row.get('WT_C', 0)):.3f} in")
        self._feat_labels['WT_ID_corr (in)'].config(text=f"{row.get('wt_id_corr_in', 0):.3f} in")
        self._feat_labels['vel (ft/s)'].config(text=f"{row.get('vel_fps', row.get('vel', 0)):.2f} ft/s")
        self._feat_labels['LRC (in)'].config(text=f"{row.get('LRC_in', row.get('LRC', 0)):.4f} in")
        self._feat_labels['Neighbor WT mode (in)'].config(text=f"{row.get('neighbor_WT_A_mode', 0):.3f} in")

        shap_raw = row.get('shap_top3', '[]')
        self.shap_chart.update(shap_raw)

        self.decision_var.set('confirm_wt_a')
        self.notes_entry.delete(0, tk.END)
        self.save_btn.state(['!disabled'])
        self._on_decision_change()

    def _on_decision_change(self) -> None:
        if self.decision_var.get() == 'manual_override':
            self.override_frame.pack(fill=tk.X, pady=(0, 4))
        else:
            self.override_frame.pack_forget()

    def _save_decision(self) -> None:
        if self._selected_row is None:
            return
        from db.database import save_phase2_decision
        row = self._selected_row
        decision = self.decision_var.get()
        notes = self.notes_entry.get().strip()
        engineer_id = self.app.engineer_id.get()

        wt_a = float(row.get('wt_a_in', row.get('WT_A_in', 0)))
        wt_pred = float(row.get('wt_predicted_in', wt_a))

        if decision == 'confirm_wt_a':
            wt_final = wt_a
        elif decision == 'accept_model':
            wt_final = wt_pred
        elif decision == 'manual_override':
            try:
                wt_final = float(self.override_entry.get())
            except ValueError:
                messagebox.showerror('Invalid', 'Enter a valid WT value in inches.')
                return
        else:
            wt_final = wt_a

        save_phase2_decision(
            run_id=self.app.run_id,
            log_dist_ft=float(row.get('log_dist_ft', 0)),
            wt_a_original=wt_a,
            wt_predicted=wt_pred,
            wt_final=wt_final,
            decision=decision,
            engineer_note=notes,
            engineer_id=engineer_id,
        )

        self.tree.mark_decided(float(row.get('log_dist_ft', 0)))
        self._reviewed_count += 1
        self._selected_row = None
        self.explanation_var.set('Decision saved.')
        self.save_btn.state(['disabled'])
        self._refresh_summary()

    def _issue_action(self, status: str) -> None:
        from db.database import update_label_issue
        sel = self.issues_tree.selection()
        for iid in sel:
            try:
                log_dist = float(iid)
                update_label_issue(self.app.run_id, log_dist, status)
                self.issues_tree.item(iid, tags=('decided',))
            except Exception:
                pass

    def _populate_results(self, predictions: list[dict]) -> None:
        self.results_tree.delete(*self.results_tree.get_children())
        for row in predictions:
            wt_a = float(row.get('wt_a_in', 0))
            wt_final = float(row.get('wt_final', wt_a))
            tags = ('changed',) if abs(wt_final - wt_a) > 0.001 else ()
            vals = (
                f"{row.get('log_dist_ft', 0):.1f}",
                row.get('component_type', ''),
                f"{wt_a:.3f}",
                f"{row.get('wt_predicted_in', 0):.3f}",
                f"{row.get('wt_smoothed_in', 0):.3f}",
                f"{wt_final:.3f}",
                f"{row.get('confidence', 0):.1%}",
                str(row.get('hmm_corrected', 0)),
                row.get('flag_reason', ''),
                row.get('decision', ''),
                row.get('engineer_note', ''),
            )
            self.results_tree.insert('', tk.END, values=vals, tags=tags)

    def _download_csv(self) -> None:
        import csv
        path = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV', '*.csv')],
            initialfile='phase2_results.csv',
        )
        if not path:
            return
        cols = [
            'Log_Dist_ft', 'Type', 'WT_A_in', 'WT_Predicted_in',
            'WT_Smoothed_in', 'WT_Final_in', 'Confidence',
            'HMM_Corrected', 'Flag_Reason', 'Decision', 'Engineer_Note',
        ]
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for item in self.results_tree.get_children():
                w.writerow(self.results_tree.item(item, 'values'))
        messagebox.showinfo('Download', f'Saved to {path}')
