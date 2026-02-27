"""
Multi-panel matplotlib dashboard for the 16x16 VO2-MTJ crossbar simulation.

Author: Ran Zhang
Date: 2026-02-27

Revised layout (16:9, 1920x1080)
---------------------------------
+-----------------------------+-----------------------+
|                             | B: Input pattern +    |
|  A: Dynamic crossbar        |    pulse bar          |
|     circuit schematic       |-----------------------|
|     (WL/BL, 1T-CAS cells,  | C: Small R heatmap    |
|      real-time MTJ state)   |-----------------------|
|                             | D: Tracked unit       |
|                             |    U(t) & R(t)        |
|                             |-----------------------|
|                             | E: Statistics         |
+-----------------------------+-----------------------+

The left panel shows a publication-quality crossbar array schematic with
per-cell MOSFET + MTJ symbols coloured by resistance state.  The right
panels retain numerical data views for scientific verification.
"""

from __future__ import annotations

from typing import Optional, List

import numpy as np
from numpy.typing import NDArray
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from crossbar_demo.config import SimConfig
from crossbar_demo.viz.circuit_schematic import CrossbarCircuitSchematic

# ── Colour / style constants ───────────────────────────────────────────

_BG = "#0e1117"
_PANEL_BG = "#1a1d23"
_FG = "#e0e0e0"
_ACCENT = "#4fc3f7"
_SPIKE_C = "#ff7043"
_WL_COLOR = "#fdd835"
_GRID_C = "#2a2a2a"
_R_COLOR = "#66bb6a"
_CMAP = "inferno"


class Dashboard:
    """Stateful matplotlib figure for the crossbar demo video."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

        rc = {
            "figure.facecolor": _BG,
            "axes.facecolor": _PANEL_BG,
            "axes.edgecolor": "#444444",
            "axes.labelcolor": _FG,
            "text.color": _FG,
            "xtick.color": _FG,
            "ytick.color": _FG,
            "font.family": "sans-serif",
            "font.size": 10,
        }

        with plt.rc_context(rc):
            self.fig = plt.figure(
                figsize=(cfg.fig_width, cfg.fig_height),
                dpi=cfg.dpi,
                facecolor=_BG,
            )
            gs = GridSpec(
                4, 2,
                figure=self.fig,
                width_ratios=[1.35, 1],
                height_ratios=[0.8, 0.75, 1.0, 0.55],
                wspace=0.22,
                hspace=0.45,
                left=0.04, right=0.96, top=0.92, bottom=0.04,
            )

            self.ax_circuit = self.fig.add_subplot(gs[:, 0])
            self.ax_input = self.fig.add_subplot(gs[0, 1])

            # Split the heatmap row: legend (left) + heatmap (right).
            gs_heat_row = gs[1, 1].subgridspec(1, 2, width_ratios=[0.7, 1],
                                                wspace=0.15)
            self.ax_legend = self.fig.add_subplot(gs_heat_row[0, 0])
            self.ax_heat = self.fig.add_subplot(gs_heat_row[0, 1])

            self.ax_wave = self.fig.add_subplot(gs[2, 1])
            self.ax_stats = self.fig.add_subplot(gs[3, 1])

        # Circuit schematic (left panel).
        self.circuit = CrossbarCircuitSchematic(self.ax_circuit, cfg)

        # Unit-cell legend (left of the small heatmap).
        CrossbarCircuitSchematic.draw_unit_cell_legend(self.ax_legend)

        # Small heatmap (right portion of the split row).
        self._heat_im: Optional[matplotlib.image.AxesImage] = None
        self._wl_rect: Optional[Rectangle] = None
        self._setup_small_heatmap()

        # Waveform history buffers.
        self._ax_wave_twin = None
        self._wave_t: List[float] = []
        self._wave_U: List[float] = []
        self._wave_R: List[float] = []
        self._wave_spikes_t: List[float] = []

        self.fig.suptitle(
            "VO\u2082 + Spintronic Memory \u2014 "
            "1T-CAS Crossbar Array Simulation",
            fontsize=14, fontweight="bold", color="white", y=0.97,
        )

    # ── small heatmap setup ─────────────────────────────────────────────

    def _setup_small_heatmap(self) -> None:
        cfg = self.cfg
        ax = self.ax_heat
        vmin, vmax = cfg.R_P / 1e3, cfg.R_AP / 1e3

        R0 = np.full((cfg.n_rows, cfg.n_cols), vmin)
        self._heat_im = ax.imshow(
            R0, cmap=_CMAP, vmin=vmin, vmax=vmax,
            aspect="equal", origin="upper", interpolation="nearest",
        )
        cbar = self.fig.colorbar(
            self._heat_im, ax=ax, fraction=0.046, pad=0.04,
        )
        cbar.set_label("R (k\u03A9)", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        ax.set_title(
            "MTJ Resistance  (k\u03A9)",
            fontsize=9, fontweight="bold", color=_ACCENT, pad=5,
        )
        ax.set_xlabel("Column", fontsize=8)
        ax.set_ylabel("Row", fontsize=8)
        ax.set_xticks(range(0, cfg.n_cols, 4))
        ax.set_yticks(range(0, cfg.n_rows, 4))
        ax.tick_params(length=0, labelsize=7)

        ax.set_xticks(np.arange(-0.5, cfg.n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, cfg.n_rows, 1), minor=True)
        ax.grid(which="minor", color=_GRID_C, linewidth=0.3)
        ax.tick_params(which="minor", length=0)

        for sp in ax.spines.values():
            sp.set_visible(False)

    # ── per-frame update ────────────────────────────────────────────────

    def update(
        self,
        R_matrix: NDArray[np.float64],
        pattern: NDArray[np.float64],
        pattern_name: str,
        active_row: int,
        I_in_row: NDArray[np.float64],
        tracked_unit: tuple,
        U_tracked: float,
        R_tracked: float,
        t_now: float,
        cycle_idx: int,
        total_spikes: int,
        spiked_now: bool,
        phase_label: str,
        spiked_mask: NDArray[np.bool_] | None = None,
    ) -> None:
        """Redraw every panel with the latest snapshot."""
        cfg = self.cfg

        self._wave_t.append(t_now * 1e6)
        self._wave_U.append(U_tracked)
        self._wave_R.append(R_tracked / 1e3)
        if spiked_now:
            self._wave_spikes_t.append(t_now * 1e6)

        # ── Left panel: circuit schematic ───────────────────────────────
        self.circuit.update(R_matrix, active_row, spiked_mask)

        # Phase / cycle annotation on the circuit panel.
        for txt in list(self.ax_circuit.texts):
            txt.remove()
        self.ax_circuit.text(
            0.01, 0.01,
            f"Cycle {cycle_idx+1}  |  Row {active_row}  |  {phase_label}",
            transform=self.ax_circuit.transAxes, fontsize=8,
            color=_WL_COLOR, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc=_PANEL_BG,
                      ec=_WL_COLOR, alpha=0.85),
        )

        # ── Small heatmap ───────────────────────────────────────────────
        R_kOhm = R_matrix / 1e3
        self._heat_im.set_data(R_kOhm)

        if self._wl_rect is not None:
            self._wl_rect.remove()
            self._wl_rect = None
        if 0 <= active_row < cfg.n_rows:
            self._wl_rect = self.ax_heat.add_patch(Rectangle(
                (-0.5, active_row - 0.5), cfg.n_cols, 1,
                linewidth=1.5, edgecolor=_WL_COLOR,
                facecolor="none", linestyle="--", zorder=5,
            ))

        # ── Input panel ─────────────────────────────────────────────────
        self._draw_input_panel(pattern, pattern_name, active_row, I_in_row)

        # ── Waveform ────────────────────────────────────────────────────
        self._draw_waveform_panel(tracked_unit)

        # ── Statistics ──────────────────────────────────────────────────
        self._draw_stats_panel(R_kOhm, t_now, cycle_idx, total_spikes)

    # ── panel drawing helpers ───────────────────────────────────────────

    def _draw_input_panel(self, pattern, pattern_name, active_row, I_in_row):
        cfg = self.cfg
        ax = self.ax_input
        ax.clear()
        ax.axis("off")
        ax.set_title(
            "Input Pattern  &  Pulse Amplitudes",
            fontsize=9, fontweight="bold", color=_ACCENT, pad=5,
        )

        inL = ax.inset_axes([0.0, 0.0, 0.38, 0.88])
        inL.imshow(pattern, cmap="gray_r", vmin=0, vmax=1,
                   aspect="equal", interpolation="nearest")
        inL.set_xticks([])
        inL.set_yticks([])
        inL.set_title(f'"{pattern_name}"', fontsize=8, color=_FG, pad=3)
        for sp in inL.spines.values():
            sp.set_color("#555555")
        if 0 <= active_row < cfg.n_rows:
            inL.axhline(y=active_row, color=_WL_COLOR, lw=1.5, ls="--")

        inR = ax.inset_axes([0.46, 0.0, 0.54, 0.88])
        cols = np.arange(cfg.n_cols)
        inR.bar(cols, I_in_row * 1e3, color=_ACCENT, width=0.6,
                edgecolor="none", alpha=0.85)
        inR.set_xlim(-0.5, cfg.n_cols - 0.5)
        inR.set_ylim(0, cfg.I_max * 1e3 * 1.15)
        inR.set_xlabel("Col", fontsize=7)
        inR.set_ylabel("I (mA)", fontsize=7)
        row_lbl = active_row if active_row >= 0 else "\u2014"
        inR.set_title(f"Row {row_lbl}", fontsize=8, color=_FG, pad=3)
        inR.tick_params(labelsize=6)
        for edge in ("top", "right"):
            inR.spines[edge].set_visible(False)
        for edge in ("bottom", "left"):
            inR.spines[edge].set_color("#555555")

    def _draw_waveform_panel(self, tracked_unit):
        cfg = self.cfg
        ax = self.ax_wave
        ax.clear()
        if self._ax_wave_twin is not None:
            self._ax_wave_twin.remove()
            self._ax_wave_twin = None

        ax.set_title(
            f"Unit [{tracked_unit[0]},{tracked_unit[1]}]  \u2014  "
            f"U(t) & R(t)",
            fontsize=9, fontweight="bold", color=_ACCENT, pad=5,
        )
        ax.set_xlabel("Time (\u03bcs)", fontsize=8)
        ax.set_ylabel("U (V)", fontsize=8, color=_ACCENT)

        if len(self._wave_t) > 2:
            t_arr = np.array(self._wave_t)
            ax.plot(t_arr, self._wave_U, color=_ACCENT, lw=0.9, label="U")
            ax.axhline(y=cfg.U_threshold, color="#777777", lw=0.6, ls=":")

            for st in self._wave_spikes_t:
                ax.axvline(x=st, color=_SPIKE_C, lw=0.7, alpha=0.45)

            ax2 = ax.twinx()
            self._ax_wave_twin = ax2
            ax2.plot(t_arr, self._wave_R, color=_R_COLOR, lw=0.9, label="R")
            ax2.set_ylabel("R (k\u03A9)", fontsize=8, color=_R_COLOR)
            ax2.tick_params(axis="y", colors=_R_COLOR, labelsize=6)
            ax2.spines["right"].set_color(_R_COLOR)
            ax2.set_ylim(cfg.R_P / 1e3 - 0.5, cfg.R_AP / 1e3 + 0.5)

        ax.tick_params(axis="y", colors=_ACCENT, labelsize=6)
        ax.tick_params(axis="x", labelsize=6)
        ax.spines["left"].set_color(_ACCENT)
        ax.spines["top"].set_visible(False)

    def _draw_stats_panel(self, R_kOhm, t_now, cycle_idx, total_spikes):
        cfg = self.cfg
        ax = self.ax_stats
        ax.clear()
        ax.axis("off")

        mean_R = np.mean(R_kOhm)
        std_R = np.std(R_kOhm)
        max_R = np.max(R_kOhm)
        max_pos = np.unravel_index(np.argmax(R_kOhm), R_kOhm.shape)

        lines = [
            f"Spikes: {total_spikes}   |   "
            f"Mode: {cfg.memory_mode.upper().replace('_','-')}",
            f"Mean R: {mean_R:.2f} k\u03A9   "
            f"\u03c3: {std_R:.3f} k\u03A9   "
            f"Max: {max_R:.2f} k\u03A9 [{max_pos[0]},{max_pos[1]}]",
            f"t = {t_now*1e6:.0f} \u03bcs   |   "
            f"Cycle {cycle_idx+1}/{cfg.n_cycles}   |   "
            f"I_read = {cfg.I_read*1e6:.1f} \u03bcA",
        ]

        ax.text(
            0.03, 0.85, "\n".join(lines),
            transform=ax.transAxes,
            fontsize=8.5, color=_FG, va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc=_PANEL_BG, ec="#444444",
                      alpha=0.92),
        )

    # ── frame export ────────────────────────────────────────────────────

    def render_frame(self) -> NDArray[np.uint8]:
        """Return the current figure canvas as an (H, W, 3) RGB array."""
        self.fig.canvas.draw()
        buf = self.fig.canvas.buffer_rgba()
        arr = np.asarray(buf)
        return arr[:, :, :3].copy()

    def clear_waveform_history(self) -> None:
        """Reset the waveform buffers (call between cycles)."""
        self._wave_t.clear()
        self._wave_U.clear()
        self._wave_R.clear()
        self._wave_spikes_t.clear()

    def close(self) -> None:
        plt.close(self.fig)
