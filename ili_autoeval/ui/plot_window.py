"""
ui/plot_window.py — Interactive scatter plot + linked table for ILI-AutoEval.

Opens as a Toplevel window. Features:
  - Filter by component type and wall-thickness class
  - Multiple Y-axis subplots sharing a common X (log distance)
  - Symbols: PIPE=filled circle, BEND=unfilled triangle, TEE/VALVE/FLANGE=star
  - Color-coded by (component type, WT_A) combination
  - Linked selection: click plot point ↔ highlight table row (and vice-versa)
  - Matplotlib NavigationToolbar zoom/pan + Reset Zoom button
"""
from __future__ import annotations

import sys
import pathlib
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import WT_CLASSES_IN

try:
    import matplotlib
    matplotlib.use('TkAgg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

# Y-axis options: (display label, [candidate column names, highest priority first])
_Y_OPTIONS: list[tuple[str, list[str]]] = [
    ('YS (psi)',       ['YS_psi',         'YS']),
    ('Pipe Len (ft)',  ['joint_length_ft', 'pipe_length_ft', 'pipe length']),
    ('WT_A (in)',      ['WT_A_in',         'WT_A']),
    ('WT_C (in)',      ['WT_C_in',         'WT_C']),
    ('WT_ID (in)',     ['WT_ID_corr_in',   'WT_ID_in', 'WT_ID']),
    ('MAG (kA/m)',     ['MAG_corr',        'MAG']),
    ('vel (ft/s)',     ['vel_fps',         'vel']),
    ('LRC (in)',       ['LRC_in',          'LRC']),
    ('rho (nΩ·m)',     ['rho']),
]

_ALL_DISPLAY_TYPES = ['PIPE', 'BEND', 'TEE', 'VALVE', 'FLANGE']
_PIPE_LIKE = frozenset({'PIPE', 'TAP', 'AGM'})
_BEND_LIKE = frozenset({'BEND'})

_PALETTE = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
    '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
]


def _resolve_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _display_type(raw: str) -> str:
    if raw in _PIPE_LIKE:
        return 'PIPE'
    if raw in _BEND_LIKE:
        return 'BEND'
    up = raw.upper()
    return up if up in ('TEE', 'VALVE', 'FLANGE') else raw


def _marker_style(dtype: str) -> tuple[str, bool]:
    """Returns (matplotlib marker string, filled bool)."""
    if dtype == 'PIPE':
        return 'o', True
    if dtype == 'BEND':
        return '^', False   # unfilled triangle
    return '*', True        # TEE, VALVE, FLANGE → star


def _lighten(hex_color: str, factor: float = 0.70) -> str:
    """Return a lightened version of a hex color for table row backgrounds."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return '#{:02x}{:02x}{:02x}'.format(
        int(r + (255 - r) * factor),
        int(g + (255 - g) * factor),
        int(b + (255 - b) * factor),
    )


class PlotWindow:
    """
    Toplevel data-explorer window.

    Parameters
    ----------
    parent : tk widget
    df     : corrected (or normalised) pipeline DataFrame
    title  : window title string
    """

    def __init__(self, parent: tk.Widget, df: pd.DataFrame,
                 title: str = 'Data Explorer') -> None:
        if not _HAS_MPL:
            messagebox.showerror(
                'matplotlib required',
                'matplotlib is not installed.\nRun:  pip install matplotlib'
            )
            return
        if 'Type' not in df.columns:
            messagebox.showerror('No data', "DataFrame has no 'Type' column.")
            return

        self._parent = parent
        self._src = df.copy().reset_index(drop=True)
        self._df: Optional[pd.DataFrame] = None
        self._color_map: dict[tuple[str, float], str] = {}
        self._scatter_entries: list[dict] = []
        self._hl_artists: list = []
        self._last_me = None  # debounce pick events

        self.win = tk.Toplevel(parent)
        self.win.title(title)
        self.win.geometry('1400x820')
        self.win.minsize(900, 600)

        self._build_ui()
        self._apply()

    # ── UI Construction ───────────────────────────────────────────────

    def _build_ui(self) -> None:
        # ── Control panel ────────────────────────────────────────────
        ctrl = ttk.Frame(self.win, padding=(6, 4))
        ctrl.pack(fill=tk.X, side=tk.TOP)

        ttk.Label(ctrl, text='Component:').pack(side=tk.LEFT, padx=(0, 4))
        self._type_vars: dict[str, tk.BooleanVar] = {}
        for ctype in _ALL_DISPLAY_TYPES:
            v = tk.BooleanVar(value=True)
            self._type_vars[ctype] = v
            ttk.Checkbutton(ctrl, text=ctype, variable=v).pack(side=tk.LEFT, padx=2)

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(ctrl, text='WT:').pack(side=tk.LEFT)
        wt_opts = ['All'] + [f'{w:.3f}"' for w in WT_CLASSES_IN]
        self._wt_var = tk.StringVar(value='All')
        ttk.Combobox(ctrl, textvariable=self._wt_var, values=wt_opts,
                     state='readonly', width=8).pack(side=tk.LEFT, padx=(2, 8))

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(ctrl, text='Y-axis\n(multi-select):').pack(side=tk.LEFT, padx=(0, 2))
        self._y_lb = tk.Listbox(ctrl, selectmode=tk.MULTIPLE, height=5,
                                exportselection=False, width=16)
        for lbl, _ in _Y_OPTIONS:
            self._y_lb.insert(tk.END, lbl)
        self._y_lb.selection_set(2)  # default: WT_A
        ys_sb = ttk.Scrollbar(ctrl, orient=tk.VERTICAL, command=self._y_lb.yview)
        self._y_lb.configure(yscrollcommand=ys_sb.set)
        self._y_lb.pack(side=tk.LEFT)
        ys_sb.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        btn_frame = ttk.Frame(ctrl)
        btn_frame.pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text='Apply',      command=self._apply).grid(row=0, column=0, padx=2, pady=1, sticky=tk.EW)
        ttk.Button(btn_frame, text='Reset Zoom', command=self._reset_zoom).grid(row=1, column=0, padx=2, pady=1, sticky=tk.EW)
        ttk.Button(btn_frame, text='All Types',  command=self._all_types).grid(row=0, column=1, padx=2, pady=1, sticky=tk.EW)
        ttk.Button(btn_frame, text='Clear Sel.', command=self._clear_sel).grid(row=1, column=1, padx=2, pady=1, sticky=tk.EW)

        # ── PanedWindow: table (left) | plot (right) ─────────────────
        pane = ttk.PanedWindow(self.win, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)

        tbl_frame = ttk.Frame(pane, padding=2)
        pane.add(tbl_frame, weight=1)

        self._tree = ttk.Treeview(tbl_frame, show='headings', selectmode='browse')
        vsb = ttk.Scrollbar(tbl_frame, orient=tk.VERTICAL,   command=self._tree.yview)
        hsb = ttk.Scrollbar(tbl_frame, orient=tk.HORIZONTAL, command=self._tree.xview)
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side=tk.RIGHT,  fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        self._tree.pack(fill=tk.BOTH, expand=True)
        self._tree.bind('<<TreeviewSelect>>', self._on_table_sel)

        plot_frame = ttk.Frame(pane, padding=2)
        pane.add(plot_frame, weight=3)

        self._fig = Figure(dpi=96)
        self._canvas = FigureCanvasTkAgg(self._fig, master=plot_frame)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._toolbar = NavigationToolbar2Tk(self._canvas, plot_frame, pack_toolbar=True)
        self._toolbar.update()
        self._canvas.mpl_connect('pick_event', self._on_pick)

        self._sv = tk.StringVar(value='Ready — click a plot point or table row to link selection')
        ttk.Label(self.win, textvariable=self._sv,
                  relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X, side=tk.BOTTOM)

    # ── Data Helpers ──────────────────────────────────────────────────

    def _sel_y(self) -> list[tuple[str, list[str]]]:
        idx = self._y_lb.curselection()
        return [_Y_OPTIONS[i] for i in idx] if idx else [_Y_OPTIONS[2]]

    def _build_df(self) -> pd.DataFrame:
        df = self._src.copy()

        df['_dt'] = df['Type'].apply(lambda t: _display_type(str(t)))
        wt_col = _resolve_col(df, ['WT_A_in', 'WT_A'])
        df['_wt'] = df[wt_col].round(3).astype(float) if wt_col else 0.0

        enabled = {t for t, v in self._type_vars.items() if v.get()}
        df = df[df['_dt'].isin(enabled)].copy()

        sel = self._wt_var.get()
        if sel != 'All':
            wt_val = float(sel.replace('"', ''))
            df = df[df['_wt'] == wt_val].copy()

        dc = _resolve_col(df, ['log_dist_ft', 'Log Dist'])
        if dc:
            df = df.sort_values(dc)

        # Assign stable colors to (type, wt) groups
        idx_offset = len(self._color_map)
        for key in df.groupby(['_dt', '_wt']).groups:
            k = (str(key[0]), float(key[1]))
            if k not in self._color_map:
                self._color_map[k] = _PALETTE[idx_offset % len(_PALETTE)]
                idx_offset += 1

        return df.reset_index(drop=True)

    # ── Apply ─────────────────────────────────────────────────────────

    def _apply(self) -> None:
        self._df = self._build_df()
        self._rebuild_table()
        self._redraw_plot()

    # ── Table ─────────────────────────────────────────────────────────

    def _rebuild_table(self) -> None:
        self._tree.delete(*self._tree.get_children())
        df = self._df

        if df is None or df.empty:
            self._tree['columns'] = ['msg']
            self._tree.heading('msg', text='No rows match current filter')
            self._tree.column('msg', width=300)
            self._sv.set('No data to display.')
            return

        y_sel = self._sel_y()
        dc    = _resolve_col(df, ['log_dist_ft', 'Log Dist'])
        wt_col = _resolve_col(df, ['WT_A_in', 'WT_A'])

        # Build column spec: (heading, data_key)
        col_spec: list[tuple[str, Optional[str]]] = [
            ('#',             '__idx__'),
            ('Type',          'Type'),
            ('WT_A (in)',     wt_col),
            ('Log Dist (ft)', dc),
        ]
        base_cols = {wt_col, dc}
        for lbl, cands in y_sel:
            col = _resolve_col(df, cands)
            if col and col not in base_cols:
                col_spec.append((lbl, col))

        heads = [h for h, _ in col_spec]
        self._tree['columns'] = heads
        widths = [42, 68] + [88] * (len(heads) - 2)
        for i, (h, _) in enumerate(col_spec):
            anc = tk.W if i <= 1 else tk.E
            self._tree.heading(h, text=h)
            self._tree.column(h, width=widths[i], stretch=True, anchor=anc)

        # Register color tags (lightened bg per group)
        for (dt, wt), color in self._color_map.items():
            tag = f'g_{dt}_{wt:.3f}'.replace('.', 'p').replace('-', 'n')
            self._tree.tag_configure(tag, background=_lighten(color, 0.72))

        for i, row in df.iterrows():
            vals: list[str] = []
            for _, key in col_spec:
                if key is None:
                    vals.append('N/A')
                elif key == '__idx__':
                    vals.append(str(i))
                elif key == 'Type':
                    vals.append(str(row.get('Type', '')))
                else:
                    try:
                        vals.append(f'{float(row[key]):.4g}')
                    except Exception:
                        vals.append(str(row.get(key, '')))
            dt  = row['_dt']
            wt  = row['_wt']
            tag = f'g_{dt}_{wt:.3f}'.replace('.', 'p').replace('-', 'n')
            self._tree.insert('', tk.END, iid=str(i), values=vals, tags=(tag,))

        self._sv.set(f'{len(df):,} rows — click a plot point or table row to link selection')

    # ── Plot ──────────────────────────────────────────────────────────

    def _redraw_plot(self) -> None:
        self._fig.clear()
        self._scatter_entries = []
        self._hl_artists = []

        df = self._df
        if df is None or df.empty:
            ax = self._fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No data matches filter',
                    transform=ax.transAxes, ha='center', va='center',
                    color='gray', fontsize=13)
            self._canvas.draw()
            return

        dc = _resolve_col(df, ['log_dist_ft', 'Log Dist'])
        if dc is None:
            ax = self._fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No log-distance column found',
                    transform=ax.transAxes, ha='center', va='center',
                    color='gray', fontsize=13)
            self._canvas.draw()
            return

        y_sel = self._sel_y()
        n = len(y_sel)
        axes = self._fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]

        legend_handles: list = []
        legend_labels:  list[str] = []
        seen_keys: set[tuple[str, float]] = set()

        for ax_i, (ax, (y_lbl, y_cands)) in enumerate(zip(axes, y_sel)):
            y_col = _resolve_col(df, y_cands)
            ax.set_ylabel(y_lbl, fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, linewidth=0.4, alpha=0.5)

            if y_col is None:
                ax.text(0.5, 0.5, f'{y_lbl}: column not available',
                        transform=ax.transAxes, ha='center', va='center',
                        color='gray', fontsize=10)
                self._hl_artists.append(
                    ax.scatter([], [], s=260, zorder=11,
                               facecolors='none', edgecolors='#ff2020', linewidths=2.5)
                )
                continue

            for (dt, wt), grp in df.groupby(['_dt', '_wt']):
                key: tuple[str, float] = (str(dt), float(wt))
                color  = self._color_map.get(key, '#888888')
                marker, filled = _marker_style(str(dt))

                x = grp[dc].values.astype(float)
                y = grp[y_col].values.astype(float)

                if filled:
                    sc = ax.scatter(x, y, facecolors=color, edgecolors='none',
                                    s=50, marker=marker, alpha=0.75, picker=6, zorder=5)
                else:
                    sc = ax.scatter(x, y, facecolors='none', edgecolors=color,
                                    linewidths=1.5, s=55, marker=marker,
                                    alpha=0.85, picker=6, zorder=5)

                self._scatter_entries.append({
                    'ax_i':       ax_i,
                    'key':        key,
                    'df_indices': grp.index.tolist(),
                    'artist':     sc,
                    'y_col':      y_col,
                })

                if ax_i == 0 and key not in seen_keys:
                    seen_keys.add(key)
                    legend_handles.append(sc)
                    legend_labels.append(f'{dt} {wt:.3f}"')

            # Highlight overlay — empty until a selection is made
            hl = ax.scatter([], [], s=260, zorder=11,
                            facecolors='none', edgecolors='#ff2020', linewidths=2.5)
            self._hl_artists.append(hl)

        axes[-1].set_xlabel('Log Distance (ft)', fontsize=9)

        if legend_handles:
            axes[0].legend(legend_handles, legend_labels,
                           loc='upper right', fontsize=8,
                           framealpha=0.85, markerscale=1.3)

        self._fig.tight_layout(h_pad=0.5)
        self._canvas.draw()

    # ── Linked Selection ──────────────────────────────────────────────

    def _on_pick(self, event) -> None:
        # Debounce: each mouse click fires one pick per artist in radius
        me = event.mouseevent
        if me is self._last_me:
            return
        self._last_me = me

        for entry in self._scatter_entries:
            if entry['artist'] is event.artist and len(event.ind):
                local_i = int(event.ind[0])
                idx_list = entry['df_indices']
                if local_i < len(idx_list):
                    self._select(idx_list[local_i])
                break

    def _on_table_sel(self, _evt=None) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        try:
            self._select(int(sel[0]))
        except ValueError:
            pass

    def _select(self, df_idx: int) -> None:
        if self._df is None or df_idx >= len(self._df):
            return

        # Sync table (unbind to avoid feedback loop)
        iid = str(df_idx)
        if self._tree.exists(iid):
            self._tree.unbind('<<TreeviewSelect>>')
            self._tree.selection_set(iid)
            self._tree.see(iid)
            self._tree.bind('<<TreeviewSelect>>', self._on_table_sel)

        # Update highlight overlay on each subplot
        row = self._df.iloc[df_idx]
        dc  = _resolve_col(self._df, ['log_dist_ft', 'Log Dist'])
        x_val = float(row[dc]) if dc else 0.0

        y_sel = self._sel_y()
        for hl, (_, y_cands) in zip(self._hl_artists, y_sel):
            y_col = _resolve_col(self._df, y_cands)
            if y_col is None or y_col not in row.index:
                hl.set_offsets(np.empty((0, 2)))
                continue
            try:
                y_val = float(row[y_col])
            except (ValueError, TypeError):
                hl.set_offsets(np.empty((0, 2)))
                continue
            if np.isnan(y_val):
                hl.set_offsets(np.empty((0, 2)))
            else:
                hl.set_offsets(np.array([[x_val, y_val]]))

        self._canvas.draw_idle()

        dist_str = f'{x_val:.1f} ft' if dc else '?'
        wc = _resolve_col(self._df, ['WT_A_in', 'WT_A'])
        wt_str = f'{float(row[wc]):.3f} in' if wc else '?'
        self._sv.set(
            f'Row {df_idx}: {row.get("Type", "?")}  |  '
            f'Log Dist = {dist_str}  |  WT_A = {wt_str}'
        )

    def _clear_sel(self) -> None:
        self._tree.selection_remove(*self._tree.selection())
        for hl in self._hl_artists:
            hl.set_offsets(np.empty((0, 2)))
        self._canvas.draw_idle()
        self._sv.set('Selection cleared.')

    def _reset_zoom(self) -> None:
        self._toolbar.home()

    def _all_types(self) -> None:
        for v in self._type_vars.values():
            v.set(True)
