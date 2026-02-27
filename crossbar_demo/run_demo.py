#!/usr/bin/env python3
"""
run_demo.py  —  Main entry point for the 16x16 VO2-MTJ crossbar simulation.

Author: Ran Zhang
Date: 2026-02-27

Usage
-----
    python -m crossbar_demo.run_demo           # default M-P-G patterns
    python -m crossbar_demo.run_demo --seed 7  # different RNG seed
    python -m crossbar_demo.run_demo --help     # all options

Outputs (in outputs/run_YYYYMMDD_HHMMSS/)
-----------------------------------------
    crossbar16x16_YYYYMMDD_HHMMSS.mp4   — animation video
    config.json                         — full parameter dump
    spike_events.csv                    — every spike: cycle, row, col, t, amp
    R_readout_cycle{N}.npy / .csv       — resistance after each cycle
    snapshot_cycle{N}.png               — key-frame screenshot
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import imageio.v3 as iio

from crossbar_demo.config import SimConfig
from crossbar_demo.array.crossbar import (
    CrossbarController,
    SpikeEvent,
    encode_row_pulses,
    get_demo_patterns,
)
from crossbar_demo.viz.dashboard import Dashboard
from crossbar_demo.io.logging import (
    save_spike_log,
    save_resistance,
    save_snapshot,
)


def _pick_tracked_unit(pattern: np.ndarray) -> tuple:
    """
    Choose a representative unit to track waveforms for.

    Heuristic: pick the cell whose pixel value is closest to the median
    among non-zero pixels, preferring rows in the middle third of the array.
    """
    nz = pattern > 0.05
    if not np.any(nz):
        return (8, 8)
    mid_rows = slice(pattern.shape[0] // 3, 2 * pattern.shape[0] // 3)
    sub = pattern[mid_rows]
    sub_nz = sub > 0.05
    if np.any(sub_nz):
        target = np.median(sub[sub_nz])
        diff = np.abs(sub - target)
        diff[~sub_nz] = 1e9
        idx = np.unravel_index(np.argmin(diff), sub.shape)
        return (idx[0] + pattern.shape[0] // 3, idx[1])
    target = np.median(pattern[nz])
    diff = np.abs(pattern - target)
    diff[~nz] = 1e9
    idx = np.unravel_index(np.argmin(diff), pattern.shape)
    return (int(idx[0]), int(idx[1]))


def run(cfg: SimConfig) -> Path:
    """Execute the full simulation and produce all output artefacts."""

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(cfg.output_root) / f"run_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg.save(out_dir / "config.json")
    print(f"[INFO] Output directory: {out_dir}")

    patterns = get_demo_patterns()
    cfg_cycles = min(cfg.n_cycles, len(patterns))

    ctrl = CrossbarController(cfg)
    dash = Dashboard(cfg)

    # Video writer setup.
    video_path = out_dir / f"crossbar16x16_{ts}.mp4"
    first_frame = dash.render_frame()
    h, w = first_frame.shape[:2]
    writer = iio.imopen(str(video_path), "w", plugin="pyav")
    writer.init_video_stream("libx264", fps=cfg.fps)

    # Determine frame decimation: we write 1 video frame every N sim steps
    # to keep the video length reasonable (~10-15 s per cycle at 30 fps).
    steps_per_row = cfg.steps_per_row()
    total_steps_per_cycle = steps_per_row * cfg.n_rows
    target_frames_per_cycle = cfg.fps * 12  # ~12 seconds of video per cycle
    decimate = max(1, total_steps_per_cycle // target_frames_per_cycle)

    print(f"[INFO] Steps/row: {steps_per_row}  |  "
          f"Decimation: 1 frame every {decimate} steps")

    global_step = 0
    t_global = 0.0

    for cyc_idx in range(cfg_cycles):
        name, pattern = patterns[cyc_idx]
        tracked = _pick_tracked_unit(pattern)
        print(f"[CYCLE {cyc_idx+1}/{cfg_cycles}] Pattern '{name}' — "
              f"tracking unit {tracked}")

        # Reset neurons (memory accumulates across rows within a cycle,
        # but neurons reset for each new cycle).
        ctrl.neurons.reset_all()
        dash.clear_waveform_history()

        # ── Title card frame (hold for 1.5 s) ──────────────────────────
        n_title_frames = int(cfg.fps * 1.5)
        R = ctrl.mem.resistance()
        for _ in range(n_title_frames):
            dash.update(
                R_matrix=R, pattern=pattern, pattern_name=name,
                active_row=-1,
                I_in_row=np.zeros(cfg.n_cols),
                tracked_unit=tracked,
                U_tracked=0.0, R_tracked=R[tracked],
                t_now=t_global, cycle_idx=cyc_idx,
                total_spikes=len(ctrl.spike_log),
                spiked_now=False,
                phase_label=f"CYCLE {cyc_idx+1}: Pattern \"{name}\" — Start",
            )
            frame = dash.render_frame()
            writer.write_frame(frame)

        # ── Row-sequential write phase ──────────────────────────────────
        for row in range(cfg.n_rows):
            I_train = encode_row_pulses(pattern[row], cfg)

            for s in range(steps_per_row):
                spiked, amps = ctrl.neurons.step(row, I_train[s], t_global)

                spiked_tracked = False
                if np.any(spiked):
                    ctrl.mem.write_spikes(row, spiked, amps)
                    for c in np.where(spiked)[0]:
                        ctrl.spike_log.append(SpikeEvent(
                            cyc_idx, row, int(c), t_global, float(amps[c])
                        ))
                    if row == tracked[0] and spiked[tracked[1]]:
                        spiked_tracked = True

                if global_step % decimate == 0:
                    R = ctrl.mem.resistance()
                    dash.update(
                        R_matrix=R, pattern=pattern, pattern_name=name,
                        active_row=row,
                        I_in_row=I_train[s],
                        tracked_unit=tracked,
                        U_tracked=float(ctrl.neurons.U[tracked]),
                        R_tracked=float(R[tracked]),
                        t_now=t_global, cycle_idx=cyc_idx,
                        total_spikes=len(ctrl.spike_log),
                        spiked_now=spiked_tracked,
                        phase_label="WRITE \u2014 row scan",
                        spiked_mask=spiked,
                    )
                    frame = dash.render_frame()
                    writer.write_frame(frame)

                t_global += cfg.dt
                global_step += 1

        # ── Readout snapshot (hold for 2 s) ─────────────────────────────
        R = ctrl.mem.resistance()
        save_resistance(R, out_dir / f"R_readout_cycle{cyc_idx+1}")

        n_hold_frames = int(cfg.fps * 2.0)
        for f_idx in range(n_hold_frames):
            dash.update(
                R_matrix=R, pattern=pattern, pattern_name=name,
                active_row=-1,
                I_in_row=np.zeros(cfg.n_cols),
                tracked_unit=tracked,
                U_tracked=0.0, R_tracked=float(R[tracked]),
                t_now=t_global, cycle_idx=cyc_idx,
                total_spikes=len(ctrl.spike_log),
                spiked_now=False,
                phase_label="READOUT \u2014 full array",
            )
            frame = dash.render_frame()
            writer.write_frame(frame)

            if f_idx == 0:
                save_snapshot(
                    dash.fig,
                    out_dir / f"snapshot_cycle{cyc_idx+1}.png",
                )

        # ── Reset memory for next cycle ─────────────────────────────────
        if cyc_idx < cfg_cycles - 1:
            # Show reset animation: hold a "RESET" frame for 1 s.
            n_reset_frames = int(cfg.fps * 1.0)
            for f_idx in range(n_reset_frames):
                frac = f_idx / max(n_reset_frames - 1, 1)
                R_fading = R * (1.0 - frac) + cfg.R_P * frac
                dash.update(
                    R_matrix=R_fading, pattern=pattern, pattern_name=name,
                    active_row=-1,
                    I_in_row=np.zeros(cfg.n_cols),
                    tracked_unit=tracked,
                    U_tracked=0.0,
                    R_tracked=float(R_fading[tracked]),
                    t_now=t_global, cycle_idx=cyc_idx,
                    total_spikes=len(ctrl.spike_log),
                    spiked_now=False,
                    phase_label="RESET — preparing next cycle",
                )
                frame = dash.render_frame()
                writer.write_frame(frame)

            ctrl.reset_for_next_cycle()

    # ── Finalise outputs ────────────────────────────────────────────────
    writer.close()
    save_spike_log(ctrl.spike_log, out_dir / "spike_events.csv")
    print(f"[DONE] Video saved to {video_path}")
    print(f"[DONE] {len(ctrl.spike_log)} spike events logged.")

    dash.close()
    return out_dir


# ── CLI ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="16x16 VO2-MTJ crossbar SNN simulation & video export."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cycles", type=int, default=3,
                        help="Number of pattern cycles (max 3 for M/P/G).")
    parser.add_argument("--memory", choices=["dw_mtj", "sot_mtj"],
                        default="dw_mtj")
    parser.add_argument("--output", type=str, default="outputs")
    args = parser.parse_args()

    cfg = SimConfig(
        seed=args.seed,
        fps=args.fps,
        n_cycles=args.cycles,
        memory_mode=args.memory,
        output_root=args.output,
    )
    run(cfg)


if __name__ == "__main__":
    main()
