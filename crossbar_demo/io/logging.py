"""
Data logging utilities for the crossbar simulation.

Author: Ran Zhang
Date: 2026-02-27

Saves spike events, resistance snapshots, configuration, and key-frame
screenshots (raster PNG + vector SVG/PDF) into a single timestamped
output directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from crossbar_demo.config import SimConfig
from crossbar_demo.array.crossbar import SpikeEvent


def save_spike_log(events: List[SpikeEvent], path: Path) -> None:
    """Write the spike event list to a CSV file."""
    rows = [
        {
            "cycle": e.cycle,
            "row": e.row,
            "col": e.col,
            "t_us": e.t * 1e6,
            "amplitude_V": e.amplitude,
        }
        for e in events
    ]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, float_format="%.6f")


def save_resistance(R: np.ndarray, path: Path, fmt: str = "both") -> None:
    """
    Save the final resistance matrix.

    Parameters
    ----------
    fmt : {"npy", "csv", "both"}
    """
    if fmt in ("npy", "both"):
        np.save(path.with_suffix(".npy"), R)
    if fmt in ("csv", "both"):
        np.savetxt(path.with_suffix(".csv"), R, delimiter=",", fmt="%.4f",
                   header=",".join(f"col{c}" for c in range(R.shape[1])))


def save_snapshot(fig, path: Path, vector: bool = True) -> None:
    """
    Save the current matplotlib figure as a high-resolution PNG and,
    optionally, as vector formats (SVG + PDF) for publication use.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : Path
        Base path (e.g. ``snapshot_cycle1.png``).  Vector files are written
        to the same directory with ``.svg`` and ``.pdf`` suffixes.
    vector : bool
        If True (default), also export SVG and PDF alongside the PNG.
    """
    fc = fig.get_facecolor()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fc)

    if vector:
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor=fc)
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor=fc)
