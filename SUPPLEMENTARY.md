# Supplementary material

**Manuscript:** *Slow gates need slow updates: timescale separation in hysteretic slow-state gated units*

---

## S1. Width scaling of the latched unit

### S1.1 Protocol

Real MNIST, classes 3 vs 8 (11,982 training images, no synthetic augmentation), binary rule switching with a phase length of $B = 40$ batches. The model is a one-hidden-layer network of width $n$, a global gain gate with $\alpha = -2$, and a counter latch with $K = 5$. Each run consists of one warm-up epoch with the gate inert and no switches, followed by one adaptation epoch with switches and the latch active. Accuracy is the mean over the adaptation epoch. Seeds are reported individually because the number of seeds differs between widths.

### S1.2 Results

**Table S1.** Width scaling. Real MNIST 3 vs 8, $B=40$, $K=5$. Mean accuracy over the adaptation epoch; the margin is the difference between the latched and ungated units. † Single seed: the two largest widths are exploratory and support the direction of the trend, not a quantitative claim.

| Width $n$ | No gate | Latch | Margin | Seeds |
|---|---|---|---|---|
| 32 | 0.544 | 0.858 | 0.314 | 3 |
| 64 | 0.555 | 0.856 | 0.301 | 3 |
| 128 | 0.572 | 0.867 | 0.295 | 3 |
| 256 | 0.536 | 0.858 | 0.322 | 2 |
| 512 | 0.592 | 0.860 | 0.268 | 3 |
| 1,024 | 0.641 | 0.858 | 0.217 | 2 |
| 2,048 | 0.707 | 0.853 | 0.146 | 2 |
| 4,096 | 0.726 | 0.831 | 0.105 | 1† |
| 8,192 | 0.756 | 0.838 | 0.082 | 1† |

Per-seed values:

| Width | No gate | Latch |
|---|---|---|
| 256 | 0.522 / 0.550 | 0.856 / 0.860 |
| 512 | 0.574 / 0.606 / 0.595 | 0.856 / 0.861 / 0.861 |
| 1,024 | 0.624 / 0.658 | 0.856 / 0.860 |
| 2,048 | 0.686 / 0.728 | 0.846 / 0.860 |
| 4,096 | 0.726 | 0.831 |
| 8,192 | 0.756 | 0.838 |

### S1.3 Reading the table

Three observations.

**The ungated baseline rises with width.** A wider hidden layer drifts less during the adaptation phase and begins to track the switch on its own: 0.536 at 256 units against 0.756 at 8,192. This is not the gate's doing — it is the capacity of the backbone compensating for the absence of state.

**The latched unit is close to constant up to about a thousand units.** Its accuracy moves between 0.858 and 0.867 for $n \le 1{,}024$, i.e. the value $1 - K/B = 0.875$ predicted by Eq. (15) up to the residual discussed in Section 6.7. Capacity does not improve it, which is what the design equation says: the accuracy is set by the ratio $K/B$, not by the size of the layer.

**Beyond a thousand units the margin narrows roughly geometrically.** From $n = 512$ to $n = 8{,}192$ the margin falls from 0.268 to 0.082, a factor of about 0.75 per doubling of width. The trend does not indicate a failure of the latch — its own accuracy declines only from 0.860 to 0.838 — but of a diminishing need for it: once the backbone can follow the rule by itself, a one-bit state adds little.

At small widths the series is not monotone (0.544 at $n=32$, 0.572 at $n=128$, 0.536 at $n=256$), which we attribute to seed noise: the ungated unit's accuracy varies by up to 0.03 between seeds at fixed width.

### S1.4 Consequence

The gate is best described as a substitute for capacity rather than an addition to it. It buys the most where the backbone is smallest, which is also the regime in which a persistent one-bit state is cheapest to implement — a coincidence that is favourable for the neuromorphic use case discussed in Section 2.5, but not evidence that the mechanism scales to large pretrained models, which we do not claim.

---

## S2. Note on the fixed test set

The official MNIST test split (`t10k`) could not be retrieved from the available mirrors during this work. All ten-class results therefore use a 50,000 / 10,000 split of the official training set, and the binary results use only the training portion. This does not affect any comparison in the paper — all conditions see the same data — but the absolute ten-class accuracies should not be compared with the literature values obtained on the official test set.

---

## S3. Device non-idealities

The unit is motivated by threshold-switching devices (Section 2.5), so a reader may ask what device imperfections do to the design equation. We did not simulate a device; instead we injected four non-idealities into the model and measured their cost. Real MNIST 3 vs 8 (9,943 images), $n = 128$, $B = 40$, three seeds.

**Table S3.** Effect of device non-idealities on the latched unit.

| Factor | Setting | Accuracy | Predicted by Eq. (15) |
|---|---|---|---|
| reference | $\alpha=-2$, $p_{\mathrm{flip}}=1$, $K=5$, $q=0$ | 0.870 | 0.875 |
| gain error | $\alpha=-1.8$ | 0.872 | 0.875 |
| gain error | $\alpha=-2.2$ | 0.870 | 0.875 |
| switching stochasticity | $p_{\mathrm{flip}}=0.90$ | 0.866 | 0.875 |
| switching stochasticity | $p_{\mathrm{flip}}=0.80$ | 0.866 | 0.875 |
| threshold drift | $K=4$ | 0.891 | 0.900 |
| threshold drift | $K=6$ | 0.851 | 0.850 |
| state retention | $q=0.01$ per trial | 0.824 | 0.875 |
| state retention | $q=0.05$ per trial | 0.767 | 0.875 |
| all four combined | $\alpha=-1.9$, $p_{\mathrm{flip}}=0.95$, $q=0.01$ | 0.826 | 0.875 |

Three findings.

**Gain error is essentially free.** Moving $\alpha$ from $-2$ to $-1.8$ or $-2.2$ changes accuracy by less than 0.003, because the readout can absorb a residual gain after the flip. A device does not need an accurate inversion, only one of the right sign.

**Switching stochasticity is cheap, provided failed flips are retried.** At $p_{\mathrm{flip}} = 0.8$ the accuracy falls by only 0.004 relative to the ideal, because a failed flip leaves the counter at its threshold and the attempt is repeated on the next trial. The requirement is that the device can be *asked again*, not that it switches first time.

**State retention is the binding constraint.** A spontaneous flip of the held state with probability $q = 0.01$ per trial costs 0.046, and $q = 0.05$ costs 0.103 — an order of magnitude more than any other factor. This is the one parameter a device must get right: the held state has to survive the block, and its lifetime, not its precision, sets the error floor.

The threshold drift result is a *confirmation* rather than a cost: changing $K$ from 4 to 6 moves accuracy from 0.891 to 0.851, tracking $1-K/B$ to within 0.01. Device-to-device variation in the threshold therefore translates into a predictable, and small, spread in accuracy.
