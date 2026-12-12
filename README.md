# When does a slow-state gate work?

Code and data for the manuscript

> Liu, Sun, Wang, Chen, *When does a slow-state gate work? Placement, timescale and detection cost*.

## What this repository contains

| Path | Contents |
|---|---|
| `MANUSCRIPT_merged.md` | Source of the manuscript |
| `MANUSCRIPT.docx` | The compiled manuscript |
| `SUPPLEMENTARY.md` | Supplementary material |
| `figs_pdf/` | The nine figures, vector PDF |
| `out/` | Figures as PNG and the result CSVs |
| `exp_*.py`, `regen_*.py` | One script per experiment; each writes its output to `out/` |
| `hsg_mnist.py` | Data loader shared by all experiments |
| `to_docx.py` | Builds the DOCX from the markdown |

## Everything runs on a laptop CPU

No GPU, no pretraining, no downloads beyond scikit-learn's bundled digits and
`fetch_openml`. A full reproduction takes about two hours on a phone-class CPU.

```bash
pip install torch numpy scikit-learn matplotlib pandas python-docx
```

## Which script produces which number

The manuscript reports seed counts per table (Sections 3.6 and 8.4). This is the
mapping from a table or figure to the script that generates it, and to the file
that holds the per-seed output.

| Manuscript | Script | Output |
|---|---|---|
| Main comparison, Fig. 8 (ten seeds) | `rerun_main_table.py` | `out/main_10seeds_v2.csv` |
| Tuned baselines, actions, oracles | `exp_final5.py` | printed per-seed |
| Table 2, Fig. 3 (gate-update period) | `hsg_phase.py 3` | `out/phase.json` |
| Table 3 (recovery profile) | `exp_t3.py` | printed per-seed |
| Table 5 (warm-up ablation) | `exp_t5.py` | printed per-seed |
| Table 6, Fig. 4 (K sweep) | `exp_ksweep_v2.py` | `out/ksweep_v2.csv` |
| Table 7 (block lengths) | `exp_t7_flips.py` | printed per-seed |
| Table 8A (four datasets) | `rerun_rest.py` | printed per-seed |
| Table 8B (hidden width) | `exp_width_v2.py` | printed per-seed |
| Table 8D (backbones) | `exp_8d_v2.py` | printed per-seed |
| Table 9A (counter variants) | `exp_cusum.py` | printed per-seed |
| Table 9B (non-periodic switching) | `exp_9b.py` | printed per-seed |
| Table 9C (long horizon, five seeds) | `exp_longhorizon.py` | printed per-seed |
| Table 10 (reward granularity) | `exp_t10.py` | printed per-seed |
| Fig. 2 (leaky two-cycle) | `regen_fig2.py` | `out/fig2_traces.npy` |
| Fig. 6 (reward noise) | `exp_noise_v2.py` | printed per-seed |
| Fig. 9 (ten-class absorption) | `regen_fig9.py` | `out/fig9_new.json` |
| §4.3 correlations, $w_s$ sign | `hsg_fullspec.py` | printed |
| §5.6 hysteresis band | `exp_band.py` | printed per-seed |
| §6.9 scalar evaluative feedback | `exp_reinforce.py` | printed per-seed |
| §6.10 real tabular benchmark | `exp_heart.py` | printed per-seed |
| §7.1.1 gate placement (3-class) | `exp_capacity2.py` | printed per-seed |
| Fig. 1 (schematic) | `fig_schematic` block in `make_figs_final.py` | `out/fig_schematic.png` |

## The protocol

Unless a script says otherwise, every experiment uses the same settings, so that
the tables share a single provenance:

- a readout **without bias**, so that the gate acts on the logits as exactly $z \mapsto -z$;
- a **reference CUSUM** counter, $c_t = \max(0, c_{t-1} + n_t - 64 r_{\mathrm{ref}})$ with
  $r_{\mathrm{ref}} = 0.35$ and flip threshold $64K$;
- $B = 40$ batches per rule block, 64 examples per batch;
- accuracy averaged over the adaptation phase.

Where a table uses a different protocol — the saturated $K = 2$ sweep in Table 5,
the batch-level counter of Table 9A, the single-run recovery profile of Table 3 —
the caption says so.

## Reproducing the document

```bash
python3 to_docx.py                       # builds MANUSCRIPT.docx
python3 to_docx.py COVER_LETTER.md out.docx
```

## Notes

- All experiments use the 50,000/10,000 training split of MNIST. The official
  `t10k` split is not used; the comparison conditions all see the same data, so
  the comparisons are unaffected.
- The ten-class control uses 50,000 training images; the phase diagram uses the
  first 20,000, as stated in its caption.
- Data files are not committed. They are fetched by scikit-learn or downloaded on
  first use by the script that needs them.
