# 16x16 VO2-MTJ Crossbar Array Simulation

Phenomenological simulation of a 16x16 crossbar array comprising 1T-CAS (one-transistor, one-compute-and-store) cells. Each cell contains a VO2-based leaky integrate-and-fire (LIF) neuron pair and a spintronic domain-wall MTJ memory with direct resistance readout.

This code accompanies the manuscript:

> *Direct Integration of Mott Neurons and Spintronic Memory for Event-Driven Spiking Neural Networks*

**Citation.** If this code is helpful for your work, please cite the above paper. DOI will be added here after publication.

## Quick start

```bash
pip install -r requirements.txt
python -m crossbar_demo.run_demo          # M-P-G patterns, 3 cycles
```

The script produces a timestamped output directory under `outputs/` containing:

| File | Description |
|------|-------------|
| `crossbar16x16_*.mp4` | Animation video (1920x1080, 24 fps) |
| `config.json` | Full parameter dump for reproducibility |
| `spike_events.csv` | Every spike: cycle, row, col, time, amplitude |
| `R_readout_cycle*.npy/.csv` | Resistance matrix after each cycle |
| `snapshot_cycle*.png` | Key-frame screenshot |

## Command-line options

```
--seed INT      RNG seed (default 42)
--fps  INT      Video frame rate (default 24)
--cycles INT    Number of pattern cycles, max 3 for M/P/G (default 3)
--memory STR    "dw_mtj" (continuous) or "sot_mtj" (binary) (default dw_mtj)
--output DIR    Output root directory (default "outputs")
```

## Physical model

* **VO2 LIF neuron** — RC-type leaky integration with threshold, reset, refractory period, and spike-amplitude recovery (Eq. 1-2 in the supplementary information).
* **DW-MTJ memory** — domain-wall position fraction *m* in [0, 1] incremented by each spike; readout via R = R_P + m(R_AP - R_P) with constant-current sensing.
* **1T gating** — row-sequential word-line scanning; inactive rows are electrically isolated (no sneak path, no standby leakage).

All parameters are documented in `crossbar_demo/config.py` and saved to `config.json` with every run.

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 authors.
