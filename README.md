# Slow gates need slow updates

Code and data for the manuscript

> Liu, Sun, Wang, Chen, *Slow gates need slow updates: timescale separation in hysteretic slow-state gated units*, submitted to Neurocomputing.

## What this repository contains

| Path | Contents |
|---|---|
| `MANUSCRIPT_merged.md` | Source of the manuscript (pandoc-style markdown) |
| `SUPPLEMENTARY.md` | Supplementary material (Table S1 width scaling, S2 note, S3 device non-idealities) |
| `figs_pdf/` | The nine figures, vector PDF |
| `out/` | Figures as PNG, all raw result logs, and the result CSVs |
| `hsg_*.py` | One script per experiment; each writes to `out/` |
| `scale_run.py` | Portable width-scaling script (`--n`, `--seeds`, `--device cuda`) |
| `data/` | MNIST index files (training split only) |
| `make_figs_final.py` | Regenerates all nine figures from the logs with the paper's palette |

## Reproducing

```bash
pip install torch numpy scikit-learn matplotlib python-docx

python3 hsg_mnist.py        # main comparison, ten seeds
python3 hsg_ksweep.py 5     # design-equation sweep, five seeds
python3 hsg_phase.py        # gate-update-period phase diagram
python3 hsg_controls2.py    # second dataset, robustness, oracle
python3 hsg_backbone.py     # CNN and attention backbones
python3 fix_A23.py          # periodic-retraining baseline, rotated/permuted MNIST
python3 fix_B1C1.py         # larger LSTM controller, nonlinear-readout absorption
python3 hsg_device.py       # device non-idealities
python3 make_figs_final.py  # all figures
```

Every result reported in the paper has a corresponding entry in `out/`.

## Notes

- The official MNIST test split (`t10k`) could not be retrieved from the available mirrors during this work; the ten-class experiments use a 50,000/10,000 split of the training set. All conditions see the same data, so the comparisons are unaffected.
- Runs were executed on a single CPU (4 threads), no GPU. Runtimes are in `REPORT_week1.md`.
