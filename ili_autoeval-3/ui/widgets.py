"""
ui/widgets.py — Reusable Tkinter widgets for ILI-AutoEval.
"""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable


class ProgressBar:
    """Indeterminate ttk.Progressbar with label."""

    def __init__(self, parent: tk.Widget) -> None:
        self.frame = ttk.Frame(parent)
        self.label = ttk.Label(self.frame, text='')
        self.label.pack(side=tk.LEFT, padx=4)
        self.bar = ttk.Progressbar(self.frame, mode='indeterminate', length=200)
        self.bar.pack(side=tk.LEFT)

    def start(self, message: str = 'Working…') -> None:
        self.label.config(text=message)
        self.bar.start(10)

    def stop(self, message: str = '') -> None:
        self.bar.stop()
        self.label.config(text=message)


class StatusBar:
    """Bottom status label. set(message) updates text."""

    def __init__(self, parent: tk.Widget) -> None:
        self.var = tk.StringVar(value='Ready')
        self.label = ttk.Label(parent, textvariable=self.var,
                               relief=tk.SUNKEN, anchor=tk.W)
        self.label.pack(side=tk.BOTTOM, fill=tk.X)

    def set(self, message: str) -> None:
        self.var.set(message)
        self.label.update_idletasks()


class FilteredTreeview:
    """
    ttk.Treeview with filter dropdown.
    Supports color coding and single-click row selection callback.
    """

    def __init__(
        self,
        parent: tk.Widget,
        columns: list[str],
        filter_options: list[str] | None = None,
        on_select: Callable[[dict], None] | None = None,
        height: int = 15,
    ) -> None:
        self.columns = columns
        self.on_select = on_select
        self._all_rows: list[dict] = []

        self.frame = ttk.Frame(parent)

        # Filter bar
        if filter_options:
            filter_bar = ttk.Frame(self.frame)
            filter_bar.pack(fill=tk.X, pady=(0, 4))
            ttk.Label(filter_bar, text='Filter:').pack(side=tk.LEFT)
            self.filter_var = tk.StringVar(value=filter_options[0])
            cb = ttk.Combobox(filter_bar, textvariable=self.filter_var,
                              values=filter_options, width=22, state='readonly')
            cb.pack(side=tk.LEFT, padx=4)
            cb.bind('<<ComboboxSelected>>', lambda e: self._apply_filter())

        # Treeview + scrollbars
        tree_frame = ttk.Frame(self.frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(tree_frame, columns=columns, show='headings',
                                 height=height, selectmode='browse')
        vsb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        for col in columns:
            self.tree.heading(col, text=col, anchor=tk.W)
            self.tree.column(col, width=110, minwidth=60, anchor=tk.W)

        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree.pack(fill=tk.BOTH, expand=True)

        # Tags for color coding
        self.tree.tag_configure('error', background='#ffcccc')
        self.tree.tag_configure('warning', background='#fff3cc')
        self.tree.tag_configure('green', background='#ccffcc')
        self.tree.tag_configure('yellow', background='#fff3cc')
        self.tree.tag_configure('red', background='#ffcccc')
        self.tree.tag_configure('italic', font=('TkDefaultFont', 9, 'italic'))
        self.tree.tag_configure('decided', foreground='#666666')
        self.tree.tag_configure('changed', background='#fff3cc')

        self.tree.bind('<<TreeviewSelect>>', self._on_tree_select)

    def load_rows(self, rows: list[dict]) -> None:
        self._all_rows = rows
        self._apply_filter()

    def _apply_filter(self) -> None:
        fval = getattr(self, 'filter_var', None)
        filt = fval.get() if fval else 'All'
        self._render(self._all_rows, filt)

    def _render(self, rows: list[dict], filt: str) -> None:
        self.tree.delete(*self.tree.get_children())
        for row in rows:
            if not self._passes_filter(row, filt):
                continue
            values = [row.get(c, '') for c in self.columns]
            tags = self._get_tags(row)
            self.tree.insert('', tk.END, values=values, tags=tags,
                             iid=str(row.get('log_dist_ft', id(row))))

    def _passes_filter(self, row: dict, filt: str) -> bool:
        if filt in ('All', ''):
            return True
        if filt == 'Errors':
            return row.get('severity') == 'error'
        if filt == 'Warnings':
            return row.get('severity') == 'warning'
        if filt.startswith('R') and len(filt) == 3:
            return filt in str(row.get('rule_ids', ''))
        if filt == 'Low Confidence':
            return float(row.get('confidence', 1.0)) < 0.65
        if filt == 'Speed Excursion':
            return int(row.get('velocity_excursion', 0)) == 1
        if filt == 'LRC Excursion':
            return int(row.get('lrc_excursion', 0)) == 1
        if filt == 'HMM Corrected':
            return int(row.get('hmm_corrected', 0)) == 1
        return True

    def _get_tags(self, row: dict) -> tuple[str, ...]:
        tags: list[str] = []
        sev = row.get('severity', '')
        if sev == 'error':
            tags.append('error')
        elif sev == 'warning':
            tags.append('warning')

        conf = float(row.get('confidence', 1.0))
        if conf >= 0.80:
            tags.append('green')
        elif conf >= 0.65:
            tags.append('yellow')
        elif 0 < conf < 1.0:
            tags.append('red')

        if int(row.get('hmm_corrected', 0)) == 1:
            tags.append('italic')
        if row.get('decision'):
            tags.append('decided')

        # Changed WT
        wt_a = row.get('wt_a_in', row.get('WT_A_in', 0))
        wt_final = row.get('wt_final', wt_a)
        if wt_final and abs(float(wt_final) - float(wt_a)) > 0.001:
            tags.append('changed')

        return tuple(tags)

    def _on_tree_select(self, _event: Any) -> None:
        sel = self.tree.selection()
        if not sel or not self.on_select:
            return
        iid = sel[0]
        for row in self._all_rows:
            if str(row.get('log_dist_ft', id(row))) == iid:
                self.on_select(row)
                break

    def mark_decided(self, log_dist_ft: float) -> None:
        iid = str(log_dist_ft)
        if self.tree.exists(iid):
            existing_tags = list(self.tree.item(iid, 'tags'))
            if 'decided' not in existing_tags:
                existing_tags.append('decided')
            self.tree.item(iid, tags=existing_tags)


class ShapBarChart:
    """
    tk.Canvas SHAP visualization. 300×120 px.
    Blue bars = positive SHAP. Orange bars = negative SHAP.
    """

    WIDTH = 300
    HEIGHT = 120
    BAR_HEIGHT = 18
    LEFT_MARGIN = 120
    RIGHT_MARGIN = 10
    TOP_MARGIN = 10

    def __init__(self, parent: tk.Widget) -> None:
        self.canvas = tk.Canvas(parent, width=self.WIDTH, height=self.HEIGHT,
                                bg='white', bd=1, relief=tk.SUNKEN)
        self.canvas.pack()

    def update(self, shap_data: list[dict] | str) -> None:
        self.canvas.delete('all')
        if isinstance(shap_data, str):
            try:
                shap_data = json.loads(shap_data)
            except Exception:
                shap_data = []

        if not shap_data:
            self.canvas.create_text(self.WIDTH // 2, self.HEIGHT // 2,
                                    text='No SHAP data', fill='gray')
            return

        max_abs = max(abs(d['shap']) for d in shap_data) or 1.0
        bar_area = self.WIDTH - self.LEFT_MARGIN - self.RIGHT_MARGIN

        for i, item in enumerate(shap_data[:3]):
            y = self.TOP_MARGIN + i * (self.BAR_HEIGHT + 10)
            feature = str(item.get('feature', ''))[:18]
            value = float(item.get('value', 0))
            shap_val = float(item.get('shap', 0))

            label = f"{feature}={value:.3f}"
            self.canvas.create_text(
                self.LEFT_MARGIN - 4, y + self.BAR_HEIGHT // 2,
                text=label, anchor=tk.E, font=('TkDefaultFont', 8)
            )

            bar_len = int(abs(shap_val) / max_abs * bar_area)
            color = '#4472C4' if shap_val >= 0 else '#ED7D31'
            self.canvas.create_rectangle(
                self.LEFT_MARGIN, y,
                self.LEFT_MARGIN + bar_len, y + self.BAR_HEIGHT,
                fill=color, outline=''
            )
            shap_label = f"{shap_val:+.3f}"
            self.canvas.create_text(
                self.LEFT_MARGIN + bar_len + 2, y + self.BAR_HEIGHT // 2,
                text=shap_label, anchor=tk.W, font=('TkDefaultFont', 8)
            )


class DecisionPanel:
    """
    Reusable engineer decision pane.
    Renders explanation, feature table, SHAP chart, radio buttons, notes, save button.
    """

    def __init__(
        self,
        parent: tk.Widget,
        explanation_text: str = '',
        feature_rows: list[tuple[str, str]] | None = None,
        shap_data: list[dict] | str = '[]',
        decision_options: list[str] | None = None,
        on_save_callback: Callable[[str, str, str], None] | None = None,
        extra_widget_factory: Callable[[tk.Widget], None] | None = None,
    ) -> None:
        self.on_save = on_save_callback
        self.frame = ttk.LabelFrame(parent, text='Decision Panel', padding=6)

        # Explanation
        ttk.Label(self.frame, text='Explanation:', font=('TkDefaultFont', 9, 'bold')).pack(anchor=tk.W)
        self.explanation_var = tk.StringVar(value=explanation_text)
        exp_label = ttk.Label(self.frame, textvariable=self.explanation_var,
                              wraplength=400, justify=tk.LEFT)
        exp_label.pack(anchor=tk.W, pady=(0, 6))

        # Feature table
        if feature_rows:
            feat_frame = ttk.Frame(self.frame)
            feat_frame.pack(fill=tk.X, pady=(0, 6))
            for row_idx, (label, value) in enumerate(feature_rows):
                ttk.Label(feat_frame, text=f"{label}:", width=22, anchor=tk.W).grid(
                    row=row_idx, column=0, sticky=tk.W)
                ttk.Label(feat_frame, text=value, anchor=tk.W).grid(
                    row=row_idx, column=1, sticky=tk.W)

        # SHAP chart
        shap_frame = ttk.LabelFrame(self.frame, text='SHAP Top Features', padding=4)
        shap_frame.pack(fill=tk.X, pady=(0, 6))
        self.shap_chart = ShapBarChart(shap_frame)
        self.shap_chart.update(shap_data)

        # Extra widget injection (e.g., classifier row)
        if extra_widget_factory:
            extra_widget_factory(self.frame)

        # Radio buttons
        self.decision_var = tk.StringVar(value='')
        self.decision_options = decision_options or ['Confirm', 'Override', 'Exclude']
        radio_frame = ttk.LabelFrame(self.frame, text='Decision', padding=4)
        radio_frame.pack(fill=tk.X, pady=(0, 6))
        for opt in self.decision_options:
            ttk.Radiobutton(radio_frame, text=opt, variable=self.decision_var,
                            value=opt).pack(side=tk.LEFT, padx=6)

        # Notes
        notes_frame = ttk.Frame(self.frame)
        notes_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(notes_frame, text='Notes:').pack(side=tk.LEFT)
        self.notes_entry = ttk.Entry(notes_frame, width=40)
        self.notes_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        # Save button
        self.save_btn = ttk.Button(self.frame, text='Save Decision', command=self._save)
        self.save_btn.pack(anchor=tk.E)

    def _save(self) -> None:
        if self.on_save:
            decision = self.decision_var.get()
            notes = self.notes_entry.get()
            self.on_save(decision, notes, '')

    def update_content(
        self,
        explanation: str,
        feature_rows: list[tuple[str, str]],
        shap_data: list[dict] | str,
    ) -> None:
        self.explanation_var.set(explanation)
        self.shap_chart.update(shap_data)
