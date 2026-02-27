"""
16x16 crossbar array controller.

Author: Ran Zhang
Date: 2026-02-27

Responsibilities
----------------
* Orchestrate the row-sequential write phase (word-line scanning).
* Generate time-domain pulse-encoded input currents from a 16x16 grey-scale
  pattern (rate coding: pixel value -> pulse amplitude).
* Coordinate neuron updates and memory writes per time-step.
* Provide built-in demo patterns (M, P, G letters, geometric shapes).

The crossbar uses a **1T-1CAS** abstraction: at any given time only the
selected word-line row is "powered on" (MOSFET gate high).  All other rows
are electrically isolated — their neurons neither integrate nor leak, and
their memories are not written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray

from crossbar_demo.config import SimConfig
from crossbar_demo.models.vo2_lif import VO2LIFArray
from crossbar_demo.models.memory import MemoryArray


# ── Built-in 16x16 demo patterns ───────────────────────────────────────

def _letter_pattern(letter: str) -> NDArray[np.float64]:
    """
    Render a single capital letter into a 16x16 grey-scale array using
    matplotlib's text engine (no GUI needed).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig, ax = plt.subplots(figsize=(1, 1), dpi=16)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.45, letter, fontsize=18, fontweight="bold",
        ha="center", va="center", family="monospace",
    )
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    grey = 1.0 - buf[:, :, 0].astype(float) / 255.0
    plt.close(fig)

    from PIL import Image
    img = Image.fromarray((grey * 255).astype(np.uint8), mode="L")
    img = img.resize((16, 16), Image.LANCZOS)
    arr = np.array(img).astype(float) / 255.0
    return arr


def _simple_letter_bitmap(letter: str) -> NDArray[np.float64]:
    """
    Hand-crafted 16x16 bitmaps for M, P, G and digits 0-3 that look
    clean at low resolution without requiring PIL/font rendering.
    """
    bitmaps = {
        "M": [
            "..##........##..",
            ".####....####...",
            ".#..##..##..#...",
            ".#...####...#...",
            ".#....##....#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            ".#..........#...",
            "................",
        ],
        "P": [
            "..##########....",
            "..#........##...",
            "..#.........#...",
            "..#.........#...",
            "..#........##...",
            "..##########....",
            "..#.............",
            "..#.............",
            "..#.............",
            "..#.............",
            "..#.............",
            "..#.............",
            "..#.............",
            "..#.............",
            "..#.............",
            "................",
        ],
        "G": [
            "....########....",
            "..##........##..",
            ".#............#.",
            ".#..............",
            ".#..............",
            ".#..............",
            ".#..............",
            ".#.....#####.#..",
            ".#.........#.#..",
            ".#.........#.#..",
            ".#.........#.#..",
            "..##.......#.#..",
            "....########.#..",
            "................",
            "................",
            "................",
        ],
        "cross": [
            "................",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            ".##############.",
            ".##############.",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            ".......##.......",
            "................",
            "................",
        ],
        "ring": [
            "................",
            ".....######.....",
            "...##......##...",
            "..#..........#..",
            ".#............#.",
            ".#............#.",
            ".#............#.",
            ".#............#.",
            ".#............#.",
            ".#............#.",
            ".#............#.",
            "..#..........#..",
            "...##......##...",
            ".....######.....",
            "................",
            "................",
        ],
    }

    key = letter if letter in bitmaps else "cross"
    rows = bitmaps[key]
    arr = np.zeros((16, 16), dtype=float)
    for r, row_str in enumerate(rows):
        for c, ch in enumerate(row_str[:16]):
            arr[r, c] = 1.0 if ch == "#" else 0.0
    return arr


def get_demo_patterns() -> List[tuple]:
    """
    Return a list of (name, 16x16_ndarray) tuples for the default demo.
    """
    return [
        ("M", _simple_letter_bitmap("M")),
        ("P", _simple_letter_bitmap("P")),
        ("G", _simple_letter_bitmap("G")),
    ]


# ── Pulse encoder ──────────────────────────────────────────────────────

def encode_row_pulses(
    pixel_row: NDArray[np.float64],
    cfg: SimConfig,
) -> NDArray[np.float64]:
    """
    Convert a row of 16 pixel grey-scale values into a (steps, n_cols)
    current waveform (rate coding).

    Each pixel generates a train of rectangular current pulses whose
    *amplitude* is proportional to the grey-scale value.  Pulse width and
    gap are fixed by the config.

    Parameters
    ----------
    pixel_row : ndarray, shape (n_cols,)
        Grey-scale values in [0, 1].
    cfg : SimConfig

    Returns
    -------
    I_train : ndarray, shape (steps_per_row, n_cols)
        Current (A) at each time-step for every column.
    """
    steps = cfg.steps_per_row()
    nc = cfg.n_cols
    I_train = np.zeros((steps, nc))

    pw_steps = max(1, int(round(cfg.pulse_width / cfg.dt)))
    gap_steps = max(1, int(round(cfg.pulse_gap / cfg.dt)))
    period = pw_steps + gap_steps

    for s in range(steps):
        phase = s % period
        if phase < pw_steps:
            I_train[s, :] = pixel_row * cfg.I_max
        # else: inter-pulse gap, current = 0

    return I_train


# ── Crossbar controller ────────────────────────────────────────────────

@dataclass
class SpikeEvent:
    """One recorded spike in the array."""
    cycle: int
    row: int
    col: int
    t: float           # absolute time (s)
    amplitude: float    # spike amplitude (V)


class CrossbarController:
    """
    Top-level simulation driver for the 16x16 crossbar.

    Usage::

        ctrl = CrossbarController(cfg)
        for cycle_idx, (name, pattern) in enumerate(patterns):
            ctrl.run_cycle(pattern, cycle_idx)
        # ctrl.spike_log contains all events; memory state is in ctrl.mem
    """

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.neurons = VO2LIFArray(cfg, self.rng)
        self.mem = MemoryArray(cfg, self.rng)
        self.spike_log: List[SpikeEvent] = []

        # Per-step callback for visualisation (set externally).
        self.on_step: Optional[callable] = None

    def run_cycle(
        self,
        pattern: NDArray[np.float64],
        cycle_idx: int,
        t_offset: float = 0.0,
    ) -> float:
        """
        Process one 16x16 pattern through the crossbar.

        Word-lines are scanned sequentially (row 0 .. row 15).
        Returns the absolute time at the end of this cycle.
        """
        cfg = self.cfg
        t = t_offset

        for row in range(cfg.n_rows):
            I_train = encode_row_pulses(pattern[row], cfg)
            steps = I_train.shape[0]

            for s in range(steps):
                spiked, amps = self.neurons.step(row, I_train[s], t)

                if np.any(spiked):
                    self.mem.write_spikes(row, spiked, amps)
                    for c in np.where(spiked)[0]:
                        self.spike_log.append(
                            SpikeEvent(cycle_idx, row, int(c), t, float(amps[c]))
                        )

                if self.on_step is not None:
                    self.on_step(
                        cycle=cycle_idx, row=row, step=s, t=t,
                        spiked=spiked, I_in=I_train[s],
                    )

                t += cfg.dt

        return t

    def reset_for_next_cycle(self) -> None:
        """Reset neurons and memory for the next processing cycle."""
        self.neurons.reset_all()
        self.mem.reset_all()
