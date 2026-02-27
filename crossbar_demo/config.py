"""
Configuration dataclass for the 16x16 VO2-MTJ crossbar simulation.

Author: Ran Zhang
Date: 2026-02-27

All physical and simulation parameters are collected here so that every run
is fully reproducible.  The dataclass serialises to / from JSON and is saved
alongside every output artefact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime
from typing import Literal


@dataclass
class SimConfig:
    """Master configuration for one simulation run."""

    # ── Array geometry ──────────────────────────────────────────────────
    n_rows: int = 16
    n_cols: int = 16

    # ── Time integration ────────────────────────────────────────────────
    # dt is the discrete integration step (seconds).
    dt: float = 1.0e-6          # 1 us
    # Total simulated time *per row* during the write phase (seconds).
    t_row_window: float = 500.0e-6   # 500 us  (matches manuscript encoding)
    # Number of processing cycles (each cycle presents one pattern).
    n_cycles: int = 3

    # ── VO2 LIF neuron (phenomenological RC model) ──────────────────────
    # Leakage time constant tau_leak (seconds).
    # The manuscript value for 5x5 um VO2 is 12 us.  For the normalised
    # phenomenological model a larger effective tau is used so that the
    # pulse-train accumulation dynamics produce realistic spiking within
    # the 500 us row window (7-8 max-amplitude pulses to first spike).
    tau_leak: float = 50.0e-6
    # Resting membrane potential (V).  Normalised for the phenomenological model.
    U_rest: float = 0.0
    # Firing threshold (V).  Normalised so that ~7 max-amplitude pulses with
    # realistic leakage trigger a spike (see VO2LIFArray._C_eff derivation).
    U_threshold: float = 1.0
    # Reset potential after spike (V).
    U_reset: float = 0.0
    # Absolute refractory period (seconds).
    t_refrac: float = 20.0e-6
    # Peak spike amplitude at full recovery (V).
    A_spike_max: float = 2.0
    # Time constant governing spike-amplitude recovery (seconds).
    # Manuscript reports full recovery in ~277-500 us; shortened here so that
    # successive spikes carry meaningful amplitude within the row window.
    tau_recovery: float = 80.0e-6

    # ── Input encoding ──────────────────────────────────────────────────
    # Maximum input current amplitude (A) for a pixel of gray-scale 1.0.
    I_max: float = 1.5e-3       # 1.5 mA (manuscript)
    # Single pulse width (seconds).
    pulse_width: float = 6.0e-6  # 6 us (manuscript)
    # Inter-pulse gap (seconds).  Kept short relative to tau_leak so that
    # sequential pulses accumulate effectively (manuscript: spiking occurs
    # when interval is reduced to ~6 us).
    pulse_gap: float = 2.0e-6

    # ── Memory (DW-MTJ / SOT-MTJ) ──────────────────────────────────────
    memory_mode: Literal["dw_mtj", "sot_mtj"] = "dw_mtj"
    # Parallel-state resistance (Ohm).
    R_P: float = 5.0e3          # 5 kOhm
    # Anti-parallel-state resistance (Ohm).
    R_AP: float = 10.0e3        # 10 kOhm
    # Conversion gain: DW displacement fraction per unit spike amplitude (V^-1).
    k_dw: float = 0.10
    # Read current (A).
    I_read: float = 1.0e-6      # 1 uA  (manuscript)

    # ── Device variability (optional) ───────────────────────────────────
    threshold_sigma_frac: float = 0.03   # +/- 3 % (manuscript Fig. S8)
    dw_noise_sigma: float = 0.005        # small additive noise on m update

    # ── Video / rendering ───────────────────────────────────────────────
    fps: int = 24
    dpi: int = 100               # 19.2 * 100 = 1920 px, 10.8 * 100 = 1080 px
    fig_width: float = 19.2
    fig_height: float = 10.8

    # ── Reproducibility ─────────────────────────────────────────────────
    seed: int = 42

    # ── Output ──────────────────────────────────────────────────────────
    output_root: str = "outputs"

    # ── Helpers ─────────────────────────────────────────────────────────
    def steps_per_row(self) -> int:
        """Number of simulation time-steps that fit inside one row window."""
        return int(round(self.t_row_window / self.dt))

    def make_output_dir(self) -> Path:
        """Create and return a timestamped output directory."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(self.output_root) / f"run_{ts}"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def save(self, path: Path) -> None:
        """Serialise the full config to a JSON file."""
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def load(cls, path: Path) -> "SimConfig":
        """Deserialise from a JSON file."""
        with open(path) as fh:
            return cls(**json.load(fh))
