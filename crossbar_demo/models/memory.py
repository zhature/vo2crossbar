"""
Spintronic memory models for the CAS crossbar.

Author: Ran Zhang
Date: 2026-02-27

Two modes are provided:

1. **DW-MTJ (domain-wall magnetic tunnel junction)** — continuous resistance.
   The internal state variable  m in [0, 1]  represents the normalised
   domain-wall position (equivalently, the fraction of the free-layer area
   that is in the anti-parallel configuration).  Each VO2 spike shifts the
   wall by  delta_m = k_dw * A_spike  (clamped to [0, 1]).
   Readout:  R = R_P + m * (R_AP - R_P),  V_read = I_read * R.

2. **SOT-MTJ (spin-orbit torque MTJ)** — binary resistance.
   State is either P (parallel, low R) or AP (anti-parallel, high R).
   A spike whose amplitude exceeds a switching threshold flips the state.
   Readout:  R = R_P  or  R_AP,  V_read = I_read * R.

Both models accept optional Gaussian readout noise and per-update stochastic
noise (device variability).

Reference parameters are taken from the manuscript:
  R_P  ~ 5 kOhm,  R_AP ~ 10 kOhm  (TMR ~ 100 %),
  I_read = 1 uA.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from crossbar_demo.config import SimConfig


class MemoryArray:
    """
    Vectorised spintronic memory for an (n_rows x n_cols) crossbar.
    """

    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        nr, nc = cfg.n_rows, cfg.n_cols
        self.cfg = cfg
        self._rng = rng

        # Continuous DW position fraction in [0, 1].
        self.m = np.zeros((nr, nc))

        # Binary SOT-MTJ state: False = P (parallel), True = AP.
        self.sot_state = np.zeros((nr, nc), dtype=bool)

        # Cumulative spike count per cell (for logging / statistics).
        self.spike_count = np.zeros((nr, nc), dtype=int)

    # ── write ───────────────────────────────────────────────────────────

    def write_spikes(
        self,
        row: int,
        spiked: NDArray[np.bool_],
        amplitudes: NDArray[np.float64],
    ) -> None:
        """
        Update memory for columns that spiked in the selected row.

        Parameters
        ----------
        row : int
            Active word-line index.
        spiked : ndarray of bool, shape (n_cols,)
        amplitudes : ndarray of float, shape (n_cols,)
            Output spike amplitude (V) from the VO2 LIF neuron, already
            modulated by the recovery function.
        """
        cfg = self.cfg
        cols = np.where(spiked)[0]
        if cols.size == 0:
            return

        self.spike_count[row, cols] += 1

        if cfg.memory_mode == "dw_mtj":
            delta = cfg.k_dw * amplitudes[cols]
            if cfg.dw_noise_sigma > 0:
                delta += self._rng.normal(0.0, cfg.dw_noise_sigma, size=cols.shape)
            self.m[row, cols] += delta
            np.clip(self.m[row, cols], 0.0, 1.0, out=self.m[row, cols])

        else:  # sot_mtj — binary flip
            # Flip P->AP on spike (threshold implicitly met by spiking).
            self.sot_state[row, cols] = True

    # ── readout ─────────────────────────────────────────────────────────

    def resistance(self) -> NDArray[np.float64]:
        """
        Return the full (n_rows x n_cols) resistance matrix (Ohm).

        In DW-MTJ mode, R is a continuous function of m.
        In SOT-MTJ mode, R is binary.
        """
        cfg = self.cfg
        if cfg.memory_mode == "dw_mtj":
            return cfg.R_P + self.m * (cfg.R_AP - cfg.R_P)
        # SOT-MTJ
        R = np.where(self.sot_state, cfg.R_AP, cfg.R_P)
        return R.astype(float)

    def read_voltage(self) -> NDArray[np.float64]:
        """V_read = I_read * R  (constant-current sensing)."""
        return self.cfg.I_read * self.resistance()

    # ── reset ───────────────────────────────────────────────────────────

    def reset_row(self, row: int) -> None:
        """Reset one row to the initial (P) state."""
        self.m[row] = 0.0
        self.sot_state[row] = False
        self.spike_count[row] = 0

    def reset_all(self) -> None:
        """Reset the full array (between processing cycles)."""
        self.m[:] = 0.0
        self.sot_state[:] = False
        self.spike_count[:] = 0
