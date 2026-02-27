"""
Phenomenological leaky integrate-and-fire (LIF) neuron model for the
VO2 Mott-memristor pair used in the CAS architecture.

Author: Ran Zhang
Date: 2026-02-27

Physical picture (Li, Lei, Zhang et al., 2025)
-----------------------------------------------
Two thermally coupled VO2 devices form one LIF neuron:
  * Device 1 — receives input current pulses and performs leaky integration.
    Between pulses the membrane potential U decays exponentially with time
    constant tau_leak (fitted to ~12 us from experiment).
  * Device 2 — biased at a sub-threshold constant current.  When device 1
    undergoes the insulator-to-metal transition (IMT), the thermal crosstalk
    triggers device 2 to fire a spike.

The spike amplitude is *not* constant: after each spike the neuron enters a
refractory / recovery period during which the next spike amplitude is reduced,
recovering exponentially with time constant tau_recovery.  This is the physical
basis for the "combinatorial readout" that maps distinct temporal patterns to
distinct domain-wall displacements.

Model equations (per time-step dt)
----------------------------------
  dU/dt = -(U - U_rest) / tau_leak + I_in(t) / C_eff        ... (1)
  if U >= U_threshold:
      emit spike with amplitude A(t)
      U <- U_reset
      start refractory timer

  A(t) = A_max * (1 - exp(-(t - t_last_spike) / tau_recovery))  ... (2)

C_eff is an effective capacitance absorbed into the input gain so that a
1.5 mA pulse for 6 us on a pixel-value-1.0 column drives U close to
threshold in a realistic number of pulses.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from crossbar_demo.config import SimConfig


class VO2LIFArray:
    """
    Vectorised LIF array for an (n_rows x n_cols) crossbar.

    All state arrays are (n_rows, n_cols).  Only the *selected row* is
    updated on each call to :meth:`step`; the access transistor for all
    other rows is assumed OFF (no bias, no integration, no leaking during
    write of another row — consistent with 1T gating).
    """

    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        nr, nc = cfg.n_rows, cfg.n_cols
        self.cfg = cfg

        # Per-unit threshold with optional device-to-device variability.
        self.U_th = np.full((nr, nc), cfg.U_threshold)
        if cfg.threshold_sigma_frac > 0:
            sigma = cfg.U_threshold * cfg.threshold_sigma_frac
            self.U_th += rng.normal(0.0, sigma, size=(nr, nc))

        # State arrays.
        self.U = np.full((nr, nc), cfg.U_rest)          # membrane potential
        self.t_last_spike = np.full((nr, nc), -1e9)      # large negative => fully recovered
        self.refrac_remaining = np.zeros((nr, nc))        # seconds remaining in refractory

        # Effective capacitance chosen so that a single max-amplitude pulse
        # raises U by roughly U_threshold / 4 (neuron fires after ~4 pulses
        # of maximum grey-scale input — a reasonable demo regime).
        self._C_eff = (cfg.I_max * cfg.pulse_width) / (cfg.U_threshold / 4.0)

    # ── public interface ────────────────────────────────────────────────

    def step(
        self,
        row: int,
        I_in: NDArray[np.float64],
        t_now: float,
    ) -> tuple:
        """
        Advance the selected *row* by one time-step dt.

        Parameters
        ----------
        row : int
            Index of the word-line that is currently selected (0-based).
        I_in : ndarray, shape (n_cols,)
            Input current delivered to each column of the selected row.
        t_now : float
            Absolute simulation time (seconds).

        Returns
        -------
        spiked : ndarray of bool, shape (n_cols,)
            True for each column that fired a spike during this step.
        amplitudes : ndarray of float, shape (n_cols,)
            Output spike amplitude (V), accounting for recovery from the
            *previous* spike.  Zero for columns that did not spike.
        """
        cfg = self.cfg
        dt = cfg.dt
        r = row

        # Decay refractory timers.
        self.refrac_remaining[r] -= dt
        np.clip(self.refrac_remaining[r], 0.0, None, out=self.refrac_remaining[r])

        active = self.refrac_remaining[r] == 0.0

        # Leaky integration (Euler forward) — only for active columns.
        dU = np.zeros(cfg.n_cols)
        dU[active] = (
            -(self.U[r, active] - cfg.U_rest) / cfg.tau_leak
            + I_in[active] / self._C_eff
        ) * dt
        self.U[r] += dU

        # Threshold comparison.
        spiked = (self.U[r] >= self.U_th[r]) & active

        # Compute spike amplitudes BEFORE updating t_last_spike, so that
        # the recovery is measured from the *previous* spike, not the current.
        amplitudes = np.zeros(cfg.n_cols)
        if np.any(spiked):
            dt_since = t_now - self.t_last_spike[r]
            dt_since = np.clip(dt_since, 0.0, None)
            amplitudes[spiked] = cfg.A_spike_max * (
                1.0 - np.exp(-dt_since[spiked] / cfg.tau_recovery)
            )

        # Reset spiking neurons.
        self.U[r, spiked] = cfg.U_reset
        self.refrac_remaining[r, spiked] = cfg.t_refrac
        self.t_last_spike[r, spiked] = t_now

        return spiked, amplitudes

    def spike_amplitude(self, row: int, t_now: float) -> NDArray[np.float64]:
        """
        Compute the output spike amplitude for each column, accounting for
        the recovery effect after the refractory period.

        A(t) = A_max * (1 - exp(-(t - t_last) / tau_recovery))

        Columns that have never spiked return A_max (fully recovered).
        """
        dt_since = t_now - self.t_last_spike[row]
        dt_since = np.clip(dt_since, 0.0, None)
        amp = self.cfg.A_spike_max * (
            1.0 - np.exp(-dt_since / self.cfg.tau_recovery)
        )
        return amp

    def reset_row(self, row: int) -> None:
        """Reset all neurons in *row* to resting state (cycle boundary)."""
        self.U[row] = self.cfg.U_rest
        self.refrac_remaining[row] = 0.0
        self.t_last_spike[row] = -1e9

    def reset_all(self) -> None:
        """Reset the full array (between processing cycles)."""
        self.U[:] = self.cfg.U_rest
        self.refrac_remaining[:] = 0.0
        self.t_last_spike[:] = -1e9
