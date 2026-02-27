"""
Publication-quality 16x16 crossbar array schematic with real-time state updates.

Author: Ran Zhang
Date: 2026-02-27

Each intersection of a word-line (WL, horizontal) and bit-line (BL, vertical)
hosts a simplified **1T-CAS cell** symbol consisting of:

  * A small dark block representing the access MOSFET (gate driven by WL).
  * A coloured block whose fill encodes the MTJ resistance state R(r,c).

The schematic updates every frame by changing only the fill colours and the
WL highlight, avoiding full redraws for smooth video performance.

A legend inset in the lower-right corner shows one enlarged cell with
complete labels (MOSFET, VO2 x2 LIF, Racetrack + MTJ, read path).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from crossbar_demo.config import SimConfig

_FET_FACE = "#37616e"
_FET_EDGE = "#2a4e5a"
_WL_DEFAULT = "#4a4a4a"
_WL_ACTIVE = "#fdd835"
_BL_COLOR = "#4a4a4a"
_SPIKE_EDGE = "#ff7043"
_LABEL_COLOR = "#999999"
_CMAP_NAME = "inferno"


class CrossbarCircuitSchematic:
    """
    Manages a single matplotlib Axes containing the crossbar circuit diagram.

    All per-cell artists are created once in __init__; the ``update`` method
    only mutates colours and line properties for maximum rendering speed.
    """

    # ── cell geometry (data-coordinate units, pitch = 1.0) ──────────────
    PITCH = 1.0
    CELL_W = 0.48
    FET_H = 0.11
    MTJ_H = 0.24
    GAP = 0.02
    GATE_STUB = 0.09

    def __init__(self, ax: plt.Axes, cfg: SimConfig):
        self.ax = ax
        self.cfg = cfg
        self.nr = cfg.n_rows
        self.nc = cfg.n_cols

        self._norm = Normalize(vmin=cfg.R_P, vmax=cfg.R_AP)
        self._cmap = plt.get_cmap(_CMAP_NAME)

        self._mtj_patches: dict[tuple, Rectangle] = {}
        self._fet_patches: dict[tuple, Rectangle] = {}
        self._spike_rings: dict[tuple, Rectangle] = {}
        self._wl_lines: list = []

        self._build(ax)

    # ── construction ────────────────────────────────────────────────────

    def _build(self, ax: plt.Axes) -> None:
        nr, nc, P = self.nr, self.nc, self.PITCH

        ax.set_xlim(-1.6, (nc - 1) * P + 1.2)
        ax.set_ylim((nr - 1) * P + 1.4, -1.6)
        ax.set_aspect("equal")
        ax.axis("off")

        self._draw_wires(ax)
        self._draw_cells(ax)
        self._draw_labels(ax)
        self._draw_colorbar()

        ax.set_title(
            "16 \u00d7 16  1T-CAS Crossbar Array",
            fontsize=12, fontweight="bold", color="#4fc3f7", pad=10,
        )

    def _draw_wires(self, ax: plt.Axes) -> None:
        nr, nc, P = self.nr, self.nc, self.PITCH
        ext = 0.65

        for c in range(nc):
            x = c * P
            ax.plot([x, x], [-ext, (nr - 1) * P + ext],
                    color=_BL_COLOR, lw=0.55, zorder=1,
                    solid_capstyle="round")

        for r in range(nr):
            y = r * P
            line, = ax.plot([-ext, (nc - 1) * P + ext], [y, y],
                            color=_WL_DEFAULT, lw=0.7, zorder=1,
                            solid_capstyle="round")
            self._wl_lines.append(line)

    def _draw_cells(self, ax: plt.Axes) -> None:
        nr, nc, P = self.nr, self.nc, self.PITCH
        w = self.CELL_W
        fh, mh, gap = self.FET_H, self.MTJ_H, self.GAP
        total_h = fh + gap + mh
        init_c = self._cmap(self._norm(self.cfg.R_P))

        for r in range(nr):
            for c in range(nc):
                cx, cy = c * P, r * P
                top = cy - total_h / 2

                # MOSFET block (fixed colour, top portion of compound cell).
                fet = Rectangle(
                    (cx - w / 2, top), w, fh,
                    facecolor=_FET_FACE, edgecolor=_FET_EDGE,
                    linewidth=0.35, zorder=3,
                )
                ax.add_patch(fet)
                self._fet_patches[(r, c)] = fet

                # Gate stub (horizontal tick connecting MOSFET to WL).
                gx = cx - w / 2
                gy = top + fh / 2
                ax.plot([gx - self.GATE_STUB, gx], [gy, gy],
                        color="#777777", lw=0.45, zorder=2)

                # MTJ coloured block (bottom portion).
                my = top + fh + gap
                mtj = Rectangle(
                    (cx - w / 2, my), w, mh,
                    facecolor=init_c, edgecolor="#3a3a3a",
                    linewidth=0.40, zorder=3,
                )
                ax.add_patch(mtj)
                self._mtj_patches[(r, c)] = mtj

                # Vertical stub between FET and MTJ.
                ax.plot([cx, cx], [top + fh, my],
                        color="#666666", lw=0.35, zorder=2)

                # Spike highlight ring (invisible by default).
                ring = Rectangle(
                    (cx - w / 2 - 0.04, top - 0.04),
                    w + 0.08, total_h + 0.08,
                    facecolor="none", edgecolor=_SPIKE_EDGE,
                    linewidth=0, zorder=6, linestyle="-",
                )
                ax.add_patch(ring)
                self._spike_rings[(r, c)] = ring

    def _draw_labels(self, ax: plt.Axes) -> None:
        P = self.PITCH
        for r in range(self.nr):
            show = (r % 4 == 0) or (r == self.nr - 1)
            if show:
                ax.text(-1.05, r * P, f"WL{r}", fontsize=6, ha="right",
                        va="center", color=_LABEL_COLOR, fontweight="bold")
        for c in range(self.nc):
            show = (c % 4 == 0) or (c == self.nc - 1)
            if show:
                ax.text(c * P, -1.0, f"BL{c}", fontsize=6, ha="center",
                        va="bottom", color=_LABEL_COLOR, fontweight="bold")

    def _draw_colorbar(self) -> None:
        sm = ScalarMappable(norm=self._norm, cmap=self._cmap)
        sm.set_array([])
        cbar = self.ax.figure.colorbar(
            sm, ax=self.ax, fraction=0.025, pad=0.015,
            shrink=0.55, anchor=(0.0, 0.5),
        )
        rp_k = self.cfg.R_P / 1e3
        rap_k = self.cfg.R_AP / 1e3
        mid_k = (rp_k + rap_k) / 2
        cbar.set_ticks([self.cfg.R_P, (self.cfg.R_P + self.cfg.R_AP) / 2,
                        self.cfg.R_AP])
        cbar.set_ticklabels([f"{rp_k:.0f}", f"{mid_k:.1f}", f"{rap_k:.0f}"])
        cbar.ax.tick_params(labelsize=7, length=2)
        cbar.set_label("R  (k\u03A9)", fontsize=8)

    # ── legend (callable on any axes) ──────────────────────────────────

    @staticmethod
    def draw_unit_cell_legend(ax: plt.Axes) -> None:
        """
        Draw one enlarged 1T-CAS cell with component labels.

        Can be called on any Axes — the dashboard places it next to the
        small heatmap so that it does not overlap the main array.
        """
        ax.set_xlim(-0.6, 3.8)
        ax.set_ylim(4.0, -1.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Unit Cell", fontsize=8, color="#cccccc", pad=4,
                      fontweight="bold")

        cx, cy = 1.5, 1.5
        bw, bh_f, bh_m = 1.8, 0.6, 1.2

        # WL arrow
        ax.annotate("", xy=(cx - bw / 2 - 0.4, cy), xytext=(-0.3, cy),
                    arrowprops=dict(arrowstyle="->", color="#aaa", lw=0.8))
        ax.text(-0.4, cy - 0.3, "WL", fontsize=6, color="#cccccc",
                ha="center", fontweight="bold")

        # MOSFET block
        top = cy - (bh_f + 0.1 + bh_m) / 2
        ax.add_patch(Rectangle(
            (cx - bw / 2, top), bw, bh_f,
            facecolor=_FET_FACE, edgecolor=_FET_EDGE, lw=0.8, zorder=3,
        ))
        ax.text(cx, top + bh_f / 2, "MOSFET", fontsize=5.5, ha="center",
                va="center", color="white", fontweight="bold", zorder=4)

        # Gate stub
        ax.plot([cx - bw / 2 - 0.35, cx - bw / 2], [top + bh_f / 2] * 2,
                color="#999999", lw=0.8, zorder=2)

        # Connection
        my = top + bh_f + 0.1
        ax.plot([cx, cx], [top + bh_f, my], color="#888888", lw=0.6, zorder=2)

        # VO2 LIF block
        ax.add_patch(Rectangle(
            (cx - bw / 2, my), bw, bh_m * 0.45,
            facecolor="#5a3a6a", edgecolor="#444444", lw=0.6, zorder=3,
        ))
        ax.text(cx, my + bh_m * 0.225, "VO\u2082\u00d72\nLIF", fontsize=5,
                ha="center", va="center", color="white", fontweight="bold",
                zorder=4, linespacing=0.9)

        # Racetrack + MTJ block
        rt_y = my + bh_m * 0.45 + 0.04
        ax.add_patch(Rectangle(
            (cx - bw / 2, rt_y), bw, bh_m * 0.55,
            facecolor="#8a5a22", edgecolor="#444444", lw=0.6, zorder=3,
        ))
        ax.text(cx, rt_y + bh_m * 0.275,
                "Racetrack\n+ MTJ", fontsize=5,
                ha="center", va="center", color="white", fontweight="bold",
                zorder=4, linespacing=0.9)

        # BL arrow
        btm = rt_y + bh_m * 0.55
        ax.annotate("", xy=(cx, btm + 0.55), xytext=(cx, btm),
                    arrowprops=dict(arrowstyle="->", color="#aaa", lw=0.8))
        ax.text(cx + 0.55, btm + 0.3, "BL", fontsize=6, color="#cccccc",
                ha="left", fontweight="bold")

        # I_read annotation
        ax.annotate(
            "I$_{read}$", xy=(cx + bw / 2 + 0.15, my + bh_m * 0.7),
            fontsize=5.5, color="#66bb6a", ha="left", va="center",
            fontweight="bold",
        )

    # ── per-frame update ────────────────────────────────────────────────

    def update(
        self,
        R_matrix: np.ndarray,
        active_row: int,
        spiked_mask: np.ndarray | None = None,
    ) -> None:
        """
        Update the schematic for one video frame.

        Parameters
        ----------
        R_matrix : (n_rows, n_cols) resistance in Ohm.
        active_row : index of the currently selected word-line (-1 = none).
        spiked_mask : optional bool array (n_cols,) indicating which columns
            in the active row spiked on this time-step.
        """
        nr, nc = self.nr, self.nc

        # MTJ fill colours.
        for r in range(nr):
            for c in range(nc):
                rgba = self._cmap(self._norm(R_matrix[r, c]))
                self._mtj_patches[(r, c)].set_facecolor(rgba)

        # MOSFET brightness: active-row FETs get a lighter colour.
        for r in range(nr):
            if r == active_row:
                for c in range(nc):
                    self._fet_patches[(r, c)].set_facecolor("#5a9aaa")
                    self._fet_patches[(r, c)].set_edgecolor("#7abaca")
            else:
                for c in range(nc):
                    self._fet_patches[(r, c)].set_facecolor(_FET_FACE)
                    self._fet_patches[(r, c)].set_edgecolor(_FET_EDGE)

        # Word-line highlighting.
        for r in range(nr):
            if r == active_row:
                self._wl_lines[r].set_color(_WL_ACTIVE)
                self._wl_lines[r].set_linewidth(1.8)
                self._wl_lines[r].set_zorder(2)
            else:
                self._wl_lines[r].set_color(_WL_DEFAULT)
                self._wl_lines[r].set_linewidth(0.7)
                self._wl_lines[r].set_zorder(1)

        # Spike event rings.
        for key in self._spike_rings:
            self._spike_rings[key].set_linewidth(0)

        if spiked_mask is not None and 0 <= active_row < nr:
            for c in range(nc):
                if spiked_mask[c]:
                    self._spike_rings[(active_row, c)].set_linewidth(1.8)
