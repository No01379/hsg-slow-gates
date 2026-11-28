# Slow gates need slow updates: timescale separation in hysteretic slow-state gated units

*Merged manuscript draft v0.2 — assembled from SECTION1–SECTION8_9. Equation numbers are global; table numbers follow order of appearance; figures are referenced as Fig. 1–3. A cross-reference checklist accompanies this file.*

---

## Abstract

Slow-state gated units maintain a state across trials and use it to modulate a fast pathway, promising adaptation to regime changes without retraining. We study a concrete instantiation, the Hysteretic Slow-state Gated unit, in which a thresholded slow state inverts the gain of a hidden layer, and show that its natural formulation fails for two independent reasons. First, leaky integration of a symmetric reward makes the gate reset as soon as performance recovers, producing a stable period-2 oscillation instead of a held state. Second, when the gate changes on the timescale of learning, the learned function becomes non-stationary and training collapses. We trace both failures to a missing timescale separation and propose a minimal fix: replace leaky integration with an integrate-and-fire counter latch, preceded by a static warm-up. The fixed unit holds its state, and its recovery time after a rule switch obeys an exact design equation, $T_{\mathrm{rec}} = K$ with block accuracy $1 - K/B$, verified for $K = 2\ldots16$ across five seeds (standard deviation below 0.01) and breaking down at $K = B/2$. We further delimit when such a gate can help at all: only when the rule change is an involution of the predicted labels, which holds exactly for binary tasks; otherwise the gate is absorbed by the readout or is not applicable. Experiments cover binary rule switching on handwritten digits and ten-class MNIST, under the full specification.

**Keywords:** slow-state gating; hysteresis; timescale separation; non-stationary learning; continual learning; neuromorphic computing

**Highlights**
- A leaky slow state cannot hold a decision: success resets the gate (period-2 oscillation).
- A gate that updates as fast as the learner destroys training; the update period must exceed the readout's adaptation time.
- An integrate-and-fire counter with a warm-up makes the gate hold, with an exact design equation $T_{\mathrm{rec}}=K$.
- A gain-inversion gate can implement a rule change only when the task is binary (Lemma 1).

---

# 1. Introduction

*(draft for Neurocomputing submission — v0.1)*

A network that has learned a rule is not usually asked to keep it forever. Rules change: a classification criterion is revised, a controller switches mode, a task is resumed after an interruption with a different convention. Retraining is the standard answer, and it is a poor one when the change is small, frequent, or must be handled within a session. What one wants instead is a component that notices the change, holds a decision about it, and lets the rest of the network adapt around that decision.

A slow state is the natural candidate. If a small set of variables integrates evidence over trials, crosses a threshold, and then persists, the network can treat the resulting state as a context signal: the fast pathway keeps its weights, and only the interpretation of its output changes. The idea has a biological precedent — plateau potentials in pyramidal neurons [1,2] are thresholded, persist for hundreds of milliseconds, and modulate a fast somatic pathway — and it has an engineering precedent in the threshold-switching behaviour of emerging memory devices [3,4].

This paper is about the gap between that idea and a working component. We study a minimal instantiation, which we call a hysteretic slow-state gate: a slow state integrates a scalar reward, a per-channel hysteresis decides when the state has crossed, and the resulting binary gate inverts the gain of a hidden layer. The unit is small enough to analyse and strong enough to have a definite failure mode. Our question is not whether it can be made to work on a benchmark, but **when it can work at all, and what it costs when it does**.

## 1.1 Three things a gate must do

A gate that reacts to a change of rule must do three things, and they are in tension.

It must **detect** the change. This is the easy part: any integrator of errors will drift when the rule changes, and crossing a threshold is a matter of choosing one.

It must **hold** the decision. This is harder than it looks. The evidence that opens a gate is the model's own error, and opening the gate is supposed to remove that error. A gate that integrates its evidence continuously therefore destroys its own justification: once the error is fixed, the integrator returns to where it started and the gate closes again.

It must **release at the right time and not before**. A gate that never changes is not a gate; but a gate that changes whenever the evidence fluctuates subjects the network to a function that moves as fast as the weights that must fit it.

Our two failure modes correspond to the last two requirements, and they are independent. Section 4 shows that the leaky gate fails at holding: it produces a reproducible period-2 oscillation, with per-block accuracy alternating between ceiling and chance (overall 0.75 on a binary rule-switching task, against 0.47 without a gate). Section 5 shows that a gate which holds its state and still changes too often fails at releasing: on a ten-class task its accuracy collapses to 0.18–0.22, and the collapse is governed not by the task's label structure but by the ratio between the gate's update period and the readout's adaptation time.

## 1.2 What we propose

Both failures have the same remedy in outline: separate the timescale of the decision from the timescale of the evidence. We replace the leaky integrator with an integrate-and-fire counter — errors accumulate, a threshold flips the gate, and the counter resets, giving the gate a refractory period — and we precede adaptation with a short warm-up in which the gate is inert and the readout learns the base mapping.

The resulting unit holds its state. On a binary rule-switching task it reaches 0.845 against 0.47 for a network without a gate, 0.47 for a GLU and 0.51 for an LSTM controller given the same information, with fewer parameters than either (Section 6, Table 6). More usefully, its recovery time is predictable: after a rule switch, it takes exactly $K$ trials to recover, where $K$ is the counter threshold, and the block accuracy is $1 - K/B$. We verify this design equation for $K = 2 \ldots 16$ over five seeds, with standard deviations below 0.01, and identify where it breaks ($K = B/2$).

## 1.3 Where the gate can work at all

The design equation is conditional, and the condition turns out to be sharp. A gain inversion acts on the logits as $z \mapsto -z$; this induces a permutation of the predicted labels if and only if the task is binary. For more than two classes, negation maps the most likely class to the least likely one, which is not a rule change at all. Two consequences follow, and we verify both.

A gate that does not change is **absorbed**: because the readout is linear, a constant diagonal gain can be undone exactly, so a stationary gate is a reparameterization rather than a computation. On ten-class MNIST a fixed gate — uniform or per-channel — leaves accuracy at 0.920, identical to no gate at all.

A gate that *does* change, on a task where the change is not an involution, is **not applicable**. This is a statement about the task, not a defect of the gate, and the distinction matters for how our results should be read: the ten-class experiments are a control, not a failure.

## 1.4 Contributions

1. **Two failure modes, diagnosed and reproduced.** A leaky slow state cannot hold a decision because success resets it, producing a phase-locked period-2 oscillation (§4). A gate that changes on the learning timescale makes the target non-stationary and prevents training (§5). The two are independent and have different signatures.
2. **A timescale criterion, measured rather than assumed.** We measure the readout's adaptation time ($\tau_{\mathrm{adapt}} \approx 30$–$40$ batches in our setting) and show that the phase transition occurs where the gate's update period approaches it. The criterion is a ratio that a designer can measure in a single short run (§5.4).
3. **A minimal fix with an exact design equation.** An integrate-and-fire counter with an explicit reset, preceded by an inert warm-up, yields a gate that holds, with $T_{\mathrm{rec}} = K$ and accuracy $1 - K/B$, valid for $K < B/2$ (§6).
4. **A realizability boundary.** A gain-inversion gate can implement a rule change only when it is an involution of the predicted labels, which holds exactly for binary tasks (Lemma 1, §7.1); otherwise the gate is either absorbed or inapplicable.

## 1.5 Scope and organisation

The paper is a characterisation, not an architecture proposal. We do not claim state-of-the-art results, and the models are deliberately small — 64 to 128 hidden units — so that the dynamics can be observed rather than inferred. The unit is not a model of the cortical plateau potential: the self-sustaining term is set to zero, and the persistence in our design comes from a counter rather than from the state itself (§3.7, §8.2). Inputs are static vectors; there is no spike coding and no within-trial dynamics.

Section 2 situates the work in four literatures. Section 3 defines the unit, the three gate variants and the evaluation protocol, including the health checks that we found necessary. Section 4 analyses the first failure, Section 5 the second, Section 6 the fix and its design equation, and Section 7 the realizability boundary. Section 8 discusses implications, relation to the biology, and limitations; Section 9 concludes.

Our takeaway is deliberately narrow and, we hope, portable: **a slow gate must be slow in two senses.** Its state must persist — it must not reset itself — and its decisions must be rare — they must occur well above the learner's timescale. A component that satisfies neither, or only one, does not degrade gracefully. It oscillates, or it prevents learning.


---

# 2. Related work

*(draft for Neurocomputing submission — v0.1)*

> **Citation note.** Entries marked *(verify)* are taken from the project's prior survey and must have their metadata re-checked against the publisher record before submission; the remaining entries are standard and were confirmed.

Four literatures bear on this paper: gated and slow-state units, hysteresis in neural models, adaptation at test time, and timescale separation in learning. We take them in turn and state, for each, what this paper does and does not claim relative to it.

## 2.1 Gated and slow-state units

Gating is the standard mechanism by which a recurrent network controls its own state. The LSTM [5] and the GRU [6] use input, forget and output gates to decide what to write, keep and read; the gated linear unit [7] and its variants [8] apply the same idea to feed-forward layers, multiplying one linear projection by a sigmoid of another. In all of these the gate is a *learned continuous function of the current input*; it has no state of its own and no threshold.

Two recent lines add a state to the gate. LT-Gate [9] integrates its input with two time constants in parallel and mixes the fast and slow branches with a learnable convex combination. DMP [10] maintains a linear slow state in each layer, of roughly 5–10% of the hidden width, and reinjects it as an additional current. Both are genuine slow states, and both are continuous: the gate is a smooth function of the state, so it can be anywhere between fully open and fully closed.

The unit studied here differs in exactly one respect, and the difference is the subject of the paper: its gate is **discrete and hysteretic**. The state must cross an upper threshold to open and a lower threshold to close, and between the thresholds it holds its previous value. This is what makes the unit capable of "deciding" rather than "modulating", and it is also what makes it fragile: the discrete transition has to happen at the right time, and the state has to hold afterwards. Sections 4–7 are about those two requirements.

We do not claim that a hysteretic gate is generally better than a continuous one. Our results say the opposite in an important sense: on a ten-class task the gate is absorbed by the readout and contributes nothing (§7.2), and even where it works, it works only under an involution condition (§7.1). What we contribute is the characterisation.

## 2.2 Hysteresis and bistability

Hysteresis is a standard ingredient in neuron models — adaptive thresholds, spike-frequency adaptation [11] and bistable membrane models all use a state-dependent threshold — and in control theory it is the canonical way to prevent a switch from chattering around a decision boundary [12]. In machine learning it appears mostly as an implementation detail (e.g. hard thresholds with straight-through estimators) rather than as a modelling choice.

Our use is closer to the control-theoretic one: the hysteresis band exists to make the gate's state persist against noise in the evidence. Section 4 shows that hysteresis alone is not enough for persistence, because the *evidence* can reverse even when the noise does not: once the gate has fixed the error that opened it, the leaky state drifts back and the gate closes again. What is needed is a state that does not integrate the reward continuously — which is why §6 replaces the leaky integrator with a counter.

## 2.3 Adaptation at test time and continual learning

A network that must adapt to a change of rule without retraining is a test-time adaptation problem. The standard approaches adjust normalisation statistics or a small set of parameters using a self-supervised objective [13], or protect important weights against interference [14,15]. These methods assume the *input distribution* shifts while the task stays fixed. Our setting is the dual: the input distribution is stationary and the *label rule* changes.

That distinction matters for what a solution can look like. Test-time adaptation can rely on the model's own predictions being mostly right, because the shift is in the inputs; a rule change makes the model's predictions systematically wrong exactly when adaptation is needed. This is why the unit in this paper cannot use a self-supervised signal, and why the reward signal — and its granularity — becomes a design variable (§6.7).

Memory-augmented networks [16,17][18,19] address a different problem again: storing knowledge across tasks. The slow state here stores a single bit — which of two rules is currently in force — and the paper is about when that bit can be set correctly and kept, not about what to store.

## 2.4 Timescale separation

Two-timescale stochastic approximation [20] is the classical analysis of systems in which one variable adapts much faster than another; the fast variable is assumed to track its equilibrium while the slow one moves. Deep learning makes implicit use of the same idea whenever a target network, a slowly updated teacher, or a frozen encoder stabilises training.

Section 5 makes the requirement explicit and quantitative for our setting. If the gate changes on a timescale comparable to the readout's adaptation time, the learning problem becomes non-stationary *by construction* and training fails. The phase diagram of Fig. 2 is, in effect, a measurement of the timescale separation that the unit requires, and the adaptation time $\tau_{\mathrm{adapt}}$ is the quantity that must be measured before the gate's update period can be chosen.

What is specific to this paper is that the requirement is *measured* for the unit rather than assumed: $\tau_{\mathrm{adapt}}$ is obtained from a short perturbation experiment (§5.3), and the result is used as a design constraint — a minimum update period — rather than as a training heuristic.

## 2.5 Neuromorphic implementation

A thresholded, hysteretic, non-volatile state is the natural operating regime of several emerging devices: Mott and diffusive memristors exhibit threshold switching with hysteresis, and hybrid CMOS–memristor circuits can hold a state between switching events without power. Recent demonstrations of reconfigurable spiking neurons from threshold-switching devices [3] and of online decoding with memristive arrays [4] suggest that the "non-volatile slow state plus volatile fast pathway" division assumed here is physically realisable.

We make no device-level claim: the paper contains no circuit simulation, and the mapping from the counter to a physical device is not developed. The connection is stated as motivation only, and a device-level treatment is left to future work. We flag it because a reviewer may reasonably ask why a discrete state with an explicit reset should be *easier* to implement than a leaky one — the answer is that an integrate-and-fire counter with a refractory period is the canonical behaviour of a threshold-switching device, whereas a leaky integrator with a learnable gain is not.

## 2.6 Positioning

The paper is not a new architecture proposal, and we do not claim state-of-the-art results on any benchmark. Its claims are of a different kind:

1. A stateful gate has two failure modes that are independent of each other, and both are reproducible and explainable (§4, §5).
2. A minimal modification — a counter with an explicit reset — removes both, at the cost of one hyperparameter, and yields an exactly predictable recovery time (§6).
3. The gate's applicability is bounded by a realizability condition that can be checked before training (§7).

Taken together these turn a component that is usually added on the strength of a biological analogy into one that can be specified, instrumented and bounded. That, rather than a benchmark number, is what we take to be the contribution.


---

# 3. The unit, the variants, and the protocol

*(draft for Neurocomputing submission — v0.1)*

> **Note on numbering.** This section assigns (1)–(8) to the core definitions. Sections 4–7 were drafted independently and carry their own local numbering; they will be renumbered on merge. Symbols are stable across drafts.

This section fixes the notation used in the rest of the paper, defines the three gate variants that the experiments compare, and states the training and evaluation protocol. It closes with an explicit statement of what the unit is *not*, because two of the claims most easily attributed to a unit of this kind are ones we do not make.

## 3.1 Architecture

The network has a fast pathway, a slow state, and a linear readout. For a trial $t$ with input $x_t \in \mathbb{R}^{d}$:

$$
u_t = \varphi\!\left(W_u x_t + b_u\right) \in \mathbb{R}^{n},
\tag{1}
$$

$$
z_t = W_o\left(\left(1 + \alpha\, p_t\right) \odot u_t\right) + b_o \in \mathbb{R}^{K},
\tag{2}
$$

where $\varphi$ is the ReLU, $n$ is the width of the hidden layer, $K$ is the number of classes, $p_t \in \{0,1\}^{n}$ is the gate, $\alpha$ is a scalar gain parameter, and $\odot$ is the elementwise product.

The gate multiplies the *post-activation* hidden layer. This placement matters: because the readout is linear, a constant gate is absorbed exactly (§7.2), and the only non-redundant action the gate can have is a change. Two consequences follow, and we adopt both as design decisions rather than accidents.

- **The gate is global.** $\alpha$ is a scalar, so the gate either inverts the whole hidden layer or leaves it alone. A per-channel gain would be an arbitrary diagonal matrix, which the readout absorbs; it would add parameters without adding expressivity. Lemma 1 in §7.1 makes the same point from the label side: a global inversion is the only gain action that can implement a rule change.
- **The useful value of $\alpha$ is $-2$.** With $p = 1$ the layer is multiplied by $-1$; with $p = 0$ it is unchanged. Intermediate values are representable but, as we show in §6, they only slow the readout's compensation.

Everything that the unit *does* therefore resides in how $p_t$ is generated. The three variants below differ only there.

## 3.2 Slow state and gate

The slow state $s_t \in \mathbb{R}^{n}$ integrates a scalar reward signal $r_t$ over trials:

$$
s_t = (1-\lambda)\, s_{t-1} + \lambda\, \sigma\!\left(w_s \cdot r_t\right),
\qquad \lambda = 1/\tau_s ,
\tag{3}
$$

with $\sigma$ the logistic function and $w_s \in \mathbb{R}^{n}$ a per-channel weight. The gate is a per-channel hysteresis on $s_t$ with thresholds $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$:

$$
p_{t,i} =
\begin{cases}
1, & s_{t,i} \ge \theta_{\mathrm{on},i},\\
0, & s_{t,i} \le \theta_{\mathrm{off},i},\\
p_{t-1,i}, & \text{otherwise}.
\end{cases}
\tag{4}
$$

All three quantities $w_s$, $\theta_{\mathrm{on}}$, $\theta_{\mathrm{off}}$ are learnable; the thresholds are initialised from the empirical quantiles of $s$ during a short warm-up, and a soft penalty keeps $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$. The reward is defined per trial, $r_t = +1$ for a correct prediction and $-1$ otherwise; §6.7 reports the variant in which it is defined per block instead.

Equation (4) is the "leaky" variant. Sections 4 and 6 argue that it cannot hold a decision, and replace it with a counter.

## 3.3 Three gate variants

| Variant | Gate | State | Used in |
|---|---|---|---|
| **No gate** | $p_t \equiv 0$ | none | baseline throughout |
| **Leaky** | Eq. (4) with Eq. (3) | continuous, resets on recovery | §4, §5 reference |
| **Latch** | counter, Eq. (5)–(6) | discrete, holds until reset | §6, §7 |

The latch replaces (3)–(4) with an integrate-and-fire counter [21] $c_t$ and an explicit flip:

$$
c_t = \max\!\left(0,\; c_{t-1} + e_t - \mathbb{1}[\text{block accuracy} \ge 0.9]\right),
\tag{5}
$$

$$
p_{t+1} = \begin{cases} 1 - p_t, & c_t \ge K,\\ p_t, & \text{otherwise},\end{cases}
\qquad c_t \leftarrow 0 \text{ on a flip},
\tag{6}
$$

where $e_t \in \{0,1\}$ is the trial-level error and $K$ is the counter threshold. The threshold $K$ is the unit's only new hyperparameter, and §6 shows that it has a direct interpretation: it is the number of trials the unit spends recovering after a rule change.

## 3.4 Training

Two details are needed to train a discrete gate.

**Straight-through estimation** [22]. The forward pass uses the hard gate (4); the backward pass uses a sigmoid surrogate centred between the two thresholds,

$$
\frac{\partial p}{\partial s} \;\approx\; \frac{1}{k}\,\sigma'\!\left(\frac{s - \bar\theta}{k}\right),
\qquad \bar\theta = \tfrac{1}{2}(\theta_{\mathrm{on}} + \theta_{\mathrm{off}}),
\tag{7}
$$

with temperature $k = 0.05$. The surrogate makes $w_s$ and the thresholds trainable even when the gate is far from switching; it does not make the gate's *behaviour* continuous, which is the point of the discrete formulation.

**Truncated backpropagation through time.** The slow state is unrolled for 10 trials and the graph is detached at the window boundary. Windows are processed in order, so the state itself is carried across windows even though the gradient is not.

All models use Adam [23] with learning rate $10^{-3}$, batch size 64, and gradient clipping at norm 1.0. A two-phase schedule (warm-up with $p\equiv 0$ and no rule switches, then adaptation with switches and the gate enabled) is used wherever the latch is active; it is defined and justified in §6.3.

## 3.5 Tasks

Three tasks are used, deliberately chosen so that the realizability condition of §7.1 is satisfied in one case and violated in the others.

- **T1, static ten-class.** MNIST [24], 50,000 training and 10,000 validation images (a split of the official training set, since the distributed test set was unavailable to us). No rule changes. Used as an entry ticket: the unit must not degrade a task it has no business improving.
- **T2, binary rule switching.** Handwritten digits, classes 3 and 8, augmented with Gaussian noise to 60,000 examples. The label is $y$ or $1-y$, switching every $B = 40$ batches. The two rules are exact inverses, so this is the favourable case of §7.1.
- **T3, ten-class negative control.** MNIST with a label permutation that no gain inversion can implement (§7.1). Used only to characterise what a firing gate does when it cannot express the required change.

$B$ and $K$ are expressed in batches (of 64 examples) rather than in individual examples, because the reward is aggregated per batch in all reported runs unless stated otherwise. §6.7 reports the per-example variant and shows that the conclusions are unchanged.

## 3.6 Metrics

Accuracy is reported **per block**, i.e. the mean over the $B$ trials between two rule changes, because that is the interval in which the gate is meant to act. §4.2 explains why a global accuracy, or a "trials to recover" metric averaged over blocks, is misleading for an oscillating unit.

Three health checks accompany every run, because a gate that does nothing produces clean-looking results:

1. **Trigger rate**: the fraction of trials with $p = 1$. A value at 0 or 1 means the mechanism was never exercised.
2. **Block flips**: the number of gate transitions per block. More than one means the state is not being held.
3. **$\alpha$ drift**: the learned value of $\alpha$. A gain that migrates towards 0 indicates that the optimiser is switching the mechanism off rather than using it.

We adopted these checks after observing that the naive metrics can be satisfied by a unit in which the gate is inert (§4.2).

## 3.7 What the unit is not

Two claims are easy to attribute to a unit of this kind, and we do not make either.

**It is not a model of the cortical plateau potential.** The unit is motivated by plateau potentials in layer-5 pyramidal neurons — a thresholded, slowly integrating state that modulates a fast pathway. But we set the self-sustaining term to zero (there is no $\gamma > 0$ in (3)), so the state cannot hold itself up; it holds only because the latch's counter does not leak. The relation to the biology is one of function, not of mechanism, and the term "plateau" is not used in this paper.

**It is not a spiking unit.** Inputs are static vectors and trials are batched; there is no spike coding and no within-trial temporal dynamics. The time constant $\tau_s$ is expressed in trials, not in milliseconds. A spiking version is a natural extension but is not evaluated here, and none of our claims depend on it.

What the unit *is*: a minimal testbed for a single question — when a state that persists across trials, and a decision that changes rarely, can help a network adapt to a change of rule. The answer, in short, is: only when the rule change is an involution, and only if the state is held and the decision is rare. Sections 4–7 establish each part of that answer.


---

# 4. Failure I: a leaky slow state cannot hold a decision

*(draft for Neurocomputing submission — v0.1)*

The unit studied in this paper was designed to solve a specific problem: a network that has learned a rule should be able to adapt when the rule changes, without retraining and without discarding what it learned. The slow state is the component that is supposed to make this possible — it accumulates evidence across trials, crosses a threshold, and holds the resulting decision while the fast pathway re-equilibrates. This section shows that the natural, leaky implementation of that idea does not hold anything. It oscillates.

## 4.1 Task and protocol

We use a binary rule-switching task built from handwritten digits (the `digits` dataset distributed with scikit-learn [25]; classes 3 and 8, augmented with Gaussian noise to 60,000 examples). Each trial presents one example; the label is either $y$ or $1-y$, and the rule flips every $B = 40$ batches. The two rules are exact inverses, so the task satisfies the realizability condition of §7.1 and is the most favourable setting the unit will encounter anywhere in this paper.

The network is a one-hidden-layer MLP with $n = 64$ units, a per-channel gate, and a gain parameter $\alpha$:

$$
u_t = \mathrm{ReLU}(W_u x_t + b_u), \qquad
z_t = W_o\big((1 + \alpha p_t) \odot u_t\big) + b_o ,
\tag{8}
$$

with the slow state and gate of Eq. (3): a leaky integrator of the trial-level reward and a per-channel hysteresis. We report per-block accuracy, i.e. the mean accuracy over the 40 batches that separate two rule switches, because that is the timescale on which the gate is supposed to act.

## 4.2 The observation


![Fig. 1](out/fig1_2cycle.png)

**Fig. 1.** The leaky gate cannot hold a decision. Top: per-batch accuracy on the binary rule-switching task, with vertical lines marking rule switches; the trace alternates between blocks at ceiling and blocks in which the gate chatters. Bottom: gate state $p$ and slow state $s$. Full specification, one seed.

Figure 1 shows the result. The per-block accuracy does not settle; it alternates between $\approx 1.0$ and $\approx 0.5$. The overall accuracy is $0.752$ over two seeds, compared with $0.469$–$0.485$ for the same network without a gate and $0.844$–$0.846$ for the latched unit of §6. The oscillation is not noise: it is present in every seed, and the block means differ by less than $0.01$ across seeds at each phase.

Two details of the data are worth recording.

**The period is exactly two blocks.** The gate is not merely noisy; it is *phase-locked* to the rule schedule with a lag of one block. In the locked blocks the gate happens to be in the state the current rule requires, and accuracy is at ceiling; in the alternating blocks it is in the state the *previous* rule required, and accuracy is at the level of a systematically wrong classifier. The lower panel of Figure 1 shows the mechanism directly: the slow state $s$ is driven up during the correct blocks and down during the incorrect ones, and $p$ follows it with a delay.

**The naive recovery metric is meaningless here.** If one measures "trials to regain 90% accuracy after a switch", the oscillating unit scores 6.3 — better than the no-gate baseline's 35. That number is an artefact: a block that happens to be in phase reaches 90% within a few trials, and the metric averages over both phases. Any evaluation of a stateful gate must therefore report per-block accuracy, or first verify that the state is being held. We used the latter as a health check throughout.

## 4.3 Why the leaky state has no attracting state

The mechanism is visible in Eq. (3). The slow state is a first-order filter driven by the reward:

$$
s_t = (1-\lambda) s_{t-1} + \lambda\,\sigma(w_s r_t),
\qquad s^\ast = \sigma(w_s r_t).
\tag{9}
$$

Because $\sigma(\cdot) \in (0,1)$ and $w_s > 0$, a correct trial drives $s_t$ towards $\sigma(w_s) \approx 0.88$ and an incorrect trial drives it towards $\sigma(-w_s) \approx 0.12$. The gate is a threshold on $s_t$: it opens when $s_t$ crosses $\theta_{\mathrm{on}}$ and closes when $s_t$ falls below $\theta_{\mathrm{off}}$.

Now consider the closed loop. The gate opens because the model is wrong. Opening the gate inverts the gain, which — on this task — makes the model right. Being right drives $s_t$ back towards $0.88$, which eventually closes the gate again, which makes the model wrong again. **Every action the gate takes removes the evidence that justified it.** There is no state in which the gate is both open and supported by the signal that opened it, because the signal is defined by the error the gate was introduced to remove.

This is the precise sense in which the leaky unit fails. It is not that the dynamics are unstable in the numerical sense — they are bounded and reproducible. It is that the leaky formulation makes the gate's own success into its reset signal.

## 4.4 Why the period is two blocks, not something else

If the gate merely reset itself, one would expect a fast oscillation with a period set by $\tau_s$. What we observe instead is a slow one, phase-locked to the task. The reason is that the gate's correction arrives one block late, and a one-block lag is self-sustaining.

Suppose the gate is in the wrong state at the start of a block. The model is then systematically wrong for that block, the counter — here, the leaky integrator — accumulates errors, and the gate flips. But by the time the flip has occurred and the fast pathway has re-equilibrated, the rule has flipped again. The gate is now correct for the *previous* rule, which is the wrong state for the current one. The same sequence repeats, always one block behind.

This is the standard signature of delayed feedback [26]: the loop locks to the driving frequency with a fixed phase lag, and the lag is stable because each correction is triggered by the preceding block's errors. The lag is set by how long the leaky integrator takes to cross its threshold (of order $\tau_s \ln$ of the distance to the fixed point), which is why the oscillation is only clean when $\tau_s$ is small compared with $B$: at $\tau_s = 2$ and $5$ the pattern becomes irregular, and at $\tau_s = 20$ the gate is too slow to track at all.

## 4.5 Ruling out the alternatives

Three explanations other than the leaky dynamics are available, and we tested each.

**Is the base task simply too hard?** No. The same network, trained on the same data with a *static* rule (no switches), reaches $0.992$ within one epoch. The representational capacity is sufficient; what fails is the switching.

**Is the oscillation an optimisation artefact?** No. It is present in every seed we ran, on both synthetic prototypes and handwritten digits, and with both per-block and per-trial reward granularity. It therefore belongs to the closed loop rather than to a particular run or initialisation.

**Is it specific to our simplified implementation?** No — it is worse under the full specification. With learnable per-channel thresholds, a learnable $w_s$, and per-trial rewards, the same task yields $0.492$–$0.519$ (per-block rewards) or a sharper $0.50/1.00$ alternation (per-trial rewards), as reported in §6.7. Making the gate more expressive makes the oscillation more regular, not less.

## 4.6 Summary of the section

- A leaky slow state driven by a symmetric reward has no attracting state: success resets the gate.
- The resulting dynamics are a phase-locked period-2 oscillation, with a one-block lag relative to the rule schedule.
- The failure is specific to the dynamics, not to capacity, optimisation, or our implementation; it is amplified by a more expressive gate.
- A stateful gate must therefore be evaluated on per-block accuracy, and any recovery-time metric must first verify that the state is actually held.

The next section isolates the second failure mode, which is independent of this one: even a gate that holds its state can destroy training if it moves faster than the learner.


---

# 5. Failure II: a gate that is faster than the learner

*(draft for Neurocomputing submission — v0.1)*

Section 4 described a gate that cannot hold its state. This section describes a second, independent failure: a gate that holds its state perfectly and still destroys the network, because it changes on the same timescale as the weights that must learn from it.

The two failures are logically independent. A gate can hold its state and be fast (a latch fired on every batch); it can be slow and fail to hold (a leaky integrator with a long $\tau_s$, which drifts continuously); or it can do both wrong at once, which is the leaky unit of Section 4. The fix of Section 6 addresses both, and it is worth being clear that it addresses two different things.

## 5.1 The manipulation

We need a gate whose state changes, but whose changes carry no information — a "null gate" that isolates the effect of change itself from the effect of a useful change. We therefore keep the network, the data, and the optimiser fixed, and resample the gate mask every $T$ batches:

$$
p^{(k)}_i \sim \mathrm{Bernoulli}(0.5), \qquad k = \lfloor t/T \rfloor .
\tag{10}
$$

Each mask is a random half-inversion of the hidden layer. Because of §7.2, a *fixed* mask is absorbed by the readout and has no effect; the only variable is how often the mask changes. The task is ten-class MNIST (20,000 training images, two epochs, three seeds); the gate is applied with $\alpha=-2$ and is not learned.

## 5.2 The phase curve


![Fig. 2](out/phase_full.png)

**Fig. 2.** (a) Steady-state accuracy against the gate update period $T$ on ten-class MNIST; the dashed line is a fixed mask. (b) Accuracy as a function of the batches elapsed since a gate change, for $T=80$ and $T=160$; the recovery time $\tau_{\mathrm{adapt}}$ is 30–40 batches.

Figure 2(a) shows steady-state accuracy as a function of $T$ on a logarithmic axis.

**Table 1.** Steady-state accuracy on ten-class MNIST as a function of the gate update period $T$ (mean of three seeds). A fixed mask is the $T=\infty$ case.

| $T$ (batches) | 1 | 2 | 5 | 10 | 20 | 40 | 80 | 160 | fixed |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy | .37 | .22 | .22 | .18 | .21 | .32 | .56 | .79 | **.93** |

Three regimes are visible.

- **$T \le 20$: collapse.** Accuracy sits at $0.18$–$0.22$, well below the $0.93$ obtained with a fixed mask and at or below the $0.10$ prior. The network does not learn a degraded solution; it fails to learn.
- **$40 \le T \le 160$: recovery, incomplete.** Accuracy climbs monotonically but has not reached the fixed-mask level even at $T = 160$, where it is $0.79$ against $0.93$.
- **$T = \infty$: absorption.** The gate has no effect at all, as established in §7.2.

## 5.3 Why: the readout cannot track a moving target

The mechanism is that the gate changes the function that the readout has to fit. If we denote by $f_T$ the function computed with mask $p^{(k)}$, the readout is being asked to minimise

$$
\sum_k \sum_{t \in [kT,(k+1)T)} \mathcal{L}\big(f_T(x_t;\theta), y_t\big)
\tag{11}
$$

with a single set of weights $\theta$. When $T$ is small compared with the time the optimiser needs to re-fit, the sum in (11) has no common minimum: successive terms pull the readout in incompatible directions, and the result is a compromise that fits none of them. This is the same obstruction as learning under a non-stationary label distribution, but generated internally by the gate rather than by the data.

To quantify the timescale, we measured the recovery profile directly. Figure 2(b) plots accuracy as a function of the number of batches elapsed since a mask change, averaged over all changes in an epoch, for $T = 80$ and $T = 160$.

**Table 2.** Recovery of accuracy after a gate change, averaged over all changes in an epoch (one seed, 20,000 training images).

| Batches since change | 0–9 | 10–19 | 20–29 | 30–39 | 40–49 |
|---|---|---|---|---|---|
| $T=160$ | .11 | .30 | .56 | .79 | .86 |
| $T=80$ | .08 | .13 | .36 | .66 | .76 |

Accuracy starts at the level of a random classifier ($\approx 0.1$), and takes roughly **30–40 batches** to approach its steady state. We denote this recovery time $\tau_{\mathrm{adapt}}$.

The phase curve is then read directly: the transition from collapse to partial recovery occurs where $T$ becomes comparable to $\tau_{\mathrm{adapt}}$. At $T = 20 \approx \tau_{\mathrm{adapt}}/2$ the gate changes before the readout has recovered; at $T = 160 \approx 5\,\tau_{\mathrm{adapt}}$ there is time to re-fit, and accuracy is high — though still short of the fixed-mask baseline, because every change destroys part of what the previous interval built.

## 5.4 The criterion, and its practical form

The results above condense into a single requirement:

> **(C2)** The gate's update period must be much larger than the readout's adaptation time, $T \gg \tau_{\mathrm{adapt}}$.

Two remarks on how to use (C2).

First, it is a *ratio*, not a constant. In our experiments $\tau_{\mathrm{adapt}}$ was 30–40 batches, but it is a property of the learner (learning rate, architecture, batch size), not of the task. A designer should measure it once — by perturbing the gate and watching the accuracy recover — and then set the update period from it. The measurement costs one short run and converts (C2) from a slogan into a number.

Second, even a generous $T$ leaves a residual cost. The fixed-mask ceiling of $0.93$ was not reached at $T = 160$; it was approached. A gate that changes $m$ times during training pays roughly $m \cdot \tau_{\mathrm{adapt}}$ batches of degraded accuracy. This is the quantitative form of the old advice that memory should be updated rarely: the cost of an update is not the update itself but the re-learning that follows it.

## 5.5 The anomaly at $T=1$

The leftmost point of Figure 2(a) does not follow the trend: at $T = 1$ accuracy rises to $0.37$ with a large variance ($\mathrm{sd} = 0.16$).

The explanation is that $T=1$ is not the limit of fast switching but a different regime. When the mask is redrawn every batch, the network faces a *distribution* of masks rather than a sequence of them, and the expected function is mask-averaged. A linear readout can then learn a solution that is insensitive to the mask — in effect, it learns the average of the two diagonal matrices, which is close to a scaled identity. The resulting solution is better than the compromised solutions in the collapsed regime, but it is not a solution to the task as posed, and its instability (the variance is an order of magnitude larger than at other points) makes it useless in practice.

We mention the point because it is easy to mistake for noise, and because it illustrates a general caution: the "fastest" gate is not the worst case in every metric.

## 5.6 Relation to Failure I

The two failures have different signatures, different causes, and different fixes.

**Table 3.** The two failure modes compared.

| | Failure I (§4) | Failure II (§5) |
|---|---|---|
| Symptom | period-2 oscillation, block-level | collapse, no learning |
| Cause | leaky state resets on recovery | non-stationary function |
| Remedy | counter latch (§6.2) | rare updates (§6.2) and warm-up (§6.3) |
| Diagnostic | per-block accuracy | phase curve vs $T$ |

A unit that fixes one and not the other still fails: the latched gate of §6 would collapse if it fired every batch, and the slow gate of this section would oscillate if it were leaky. The next section introduces a single change that satisfies both — an integrate-and-fire counter with an explicit refractory period — together with a warm-up phase that makes the first update informative.

## 5.7 Summary of the section

- A gate that changes on the timescale of learning makes the target non-stationary and prevents training: accuracy falls to $0.18$–$0.22$.
- The relevant timescale is the readout's adaptation time, measured here at 30–40 batches; the transition occurs when the gate's update period approaches it.
- Even a gate that changes rarely pays a residual cost, because each change forces re-learning.
- The anomaly at $T=1$ is a change of regime, not noise.


---

# 6. A latch that holds: from leaky integration to integrate-and-fire

*(draft for Neurocomputing submission — v0.1)*

Sections 4 and 5 showed that the natural formulation of the HSG fails in two distinct ways: a leaky slow state resets itself once performance recovers, and a gate that updates on the timescale of learning destabilises the readout. Both failures share a single cause — the gate has no mechanism that makes its state *persist* across the interval in which it is needed. In this section we replace leaky integration with an integrate-and-fire counter, add a short pretraining phase, and show that the resulting unit holds its state and obeys an exact design equation.

## 6.1 Why leaky integration cannot hold

Let $s_t \in [0,1]^n$ be the slow state and $p_t \in \{0,1\}^n$ the gate, with

$$
s_t = (1-\lambda)\, s_{t-1} + \lambda\, \sigma\!\left(w_s \cdot r_t\right),
\qquad \lambda = 1/\tau_s ,
\tag{12}
$$

where $r_t \in \{-1,+1\}$ is the trial-level reward and $\sigma$ is the logistic function. The gate is a per-channel hysteresis on $s_t$ with thresholds $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$.

Equation (12) has a fixed point at $s^\ast = \sigma(w_s r_t)$. Because $r_t$ is positive whenever the model is correct, $s_t$ is driven *back* towards $s^\ast$ as soon as the error that opened the gate disappears. With a symmetric reward the gate therefore has no attracting state: it opens on errors and closes on recovery, and the closed loop settles into a period-2 orbit in which the gate is correct on one block and wrong on the next. Figure 1 shows the orbit for the full specification (learnable per-channel thresholds, learnable $w_s$, per-trial rewards); the per-block mean accuracy alternates between $\approx 1.0$ and $\approx 0.5$, and within the failing blocks the gate flips several times per block.

The point is not that the dynamics are noisy — they are deterministic and reproducible across seeds. The point is that **the leaky state contains no memory of the decision it just made**. Once performance recovers, the evidence that justified the previous decision has decayed away.

## 6.2 The latch

We replace (1) with an integrate-and-fire counter. Let $e_t = \mathbb{1}[\hat{y}_t \neq y_t]$ be the trial-level error indicator and $c_t$ a non-negative counter,

$$
c_t = \max\!\left(0,\; c_{t-1} + e_t - \mathbb{1}[\text{block accuracy} \ge 0.9]\right),
\tag{13}
$$

$$
p_{t+1} =
\begin{cases}
1 - p_t, & c_t \ge K,\\[2pt]
p_t, & \text{otherwise},
\end{cases}
\qquad c_t \leftarrow 0 \ \text{on a flip.}
\tag{14}
$$

Three properties distinguish (2)–(3) from (1).

**(i) The state is an accumulator, not a filter.** Errors add; they are not weighted against a decaying trace. A single recovered block does not cancel a decision.

**(ii) The transition is discrete and rare.** The gate changes only when $K$ errors have accumulated. Between transitions $p_t$ is constant, so the function computed by the network is piecewise stationary — the condition identified in Section 5 as necessary for stable learning.

**(iii) The reset is explicit.** After a flip the counter returns to zero, so the next transition requires a fresh burst of $K$ errors. This is a refractory period: the gate cannot chatter.

The latch is the discrete analogue of the plateau potential that motivated the unit in Section 1 — a thresholded, self-holding state that is released by an explicit signal rather than by decay. Unlike the leaky formulation, it does not claim to reproduce the subthreshold dynamics of a dendrite; it reproduces the *decision* those dynamics implement.

## 6.3 Warming up the readout

The latch alone is not sufficient. If the gate is active from the first trial, the counter fires before the readout has formed, and the network never converges (we observe accuracies of $0.49$–$0.52$ in this regime). The fix is a two-phase schedule:

- **Phase 1 (warm-up).** Train with $p \equiv 0$ and *no rule switches*. The readout learns the base mapping; the gate is inert.
- **Phase 2 (adaptation).** Enable rule switches and the latch. The readout is already correct, so the first switch produces a clean burst of errors and the latch fires exactly once.

The schedule is not a tuning trick: it reflects the fact that a threshold detector is only informative once there is a signal above threshold to detect. In biological terms it separates consolidation from adaptation; in engineering terms it is a curriculum on the *gate*, not on the task.

## 6.4 A design equation

Under the following assumption the behaviour of the latched unit is exactly predictable.

> **(A1)** The logits required by the two rules are negatives of one another up to an additive constant, $z^{(B)} = -z^{(A)} + c$, and the gate is a global gain inversion with $\alpha = -2$. By Lemma 1 (§7.1) this makes the rule change a genuine involution of the predicted labels, which is possible exactly when the task is binary.

Under (A1), every trial in a block following a switch is misclassified until the gate flips. Hence $e_t = 1$ for all $t$ in the block, the counter increases by one per trial, and the flip occurs at trial $K$. The inversion then restores the correct mapping exactly, so the remaining $B-K$ trials are correct.

> **Proposition 1.** Under (A1), the recovery time after a rule switch and the block accuracy of the latched unit are
> $$ T_{\mathrm{rec}} = K, \qquad \mathrm{Acc} = 1 - \frac{K}{B}, \tag{15} $$
> where $B$ is the block length in trials.

Equation (15) is a *design* equation rather than a discovery: the recovery time is, by construction, the number of errors the counter must accumulate. Its content lies in the assumption. (A1) is not automatically satisfied: it fails whenever the new rule is not a sign inversion, and — as Lemma 1 makes precise — a sign inversion is a genuine rule change only for binary tasks. The leaky unit of §6.1 satisfies none of it. What (4) buys is a predictable trade-off: the designer chooses a recovery budget $K$ and reads off the steady-state accuracy.

## 6.5 Verification

We swept $K \in \{2,3,5,8,10,16,20\}$ with $B = 40$ over five seeds, using the binary rule-switching task of Section 4 (handwritten digits, classes 3 vs 8, rules inverted every 40 batches). 
![Fig. 3](out/k_law5.png)

**Fig. 3.** The design equation. Left: recovery time against $K$ (dashed: $y=K$). Right: block accuracy against $K$ (dashed: $1-K/B$). Five seeds; error bars are standard deviations; $B=40$.

Table 4 reports the raw data; Figure 3 plots it against Eq. (15).

**Table 4.** Verification of the design equation over five seeds, $B=40$.

| $K$ | $T_{\mathrm{rec}}$ (measured) | $K$ (predicted) | Acc (measured) | $1-K/B$ |
|---|---|---|---|---|
| 2 | 2.0 | 2 | 0.948 | 0.950 |
| 3 | 3.0 | 3 | 0.923 | 0.925 |
| 5 | 5.0 | 5 | 0.874 | 0.875 |
| 8 | 8.0 | 8 | 0.801 | 0.800 |
| 10 | 10.0 | 10 | 0.752 | 0.750 |
| 16 | 16.0 | 16 | 0.601 | 0.600 |
| 20 | 20.3–22.2 | 20 | 0.538–0.562 | 0.500 |

For $K \le 16$ the measured recovery time equals $K$ exactly and the measured accuracy matches $1-K/B$ to within $0.003$; the standard deviation across seeds is below $0.01$ at every $K$. The equation is not fitted — the dashed lines in Figure 3 are (4) with no free parameters.

## 6.6 Where the equation stops working

At $K = 20 = B/2$ the law breaks: recovery rises to $20.3$–$22.2$ and accuracy falls below the prediction. The reason is structural. The counter needs $K$ trials to accumulate, and the block must still contain enough correct trials for the flip to be *observed* as an improvement. When $K$ approaches $B/2$ the two requirements collide, and beyond $K = B/2$ the gate cannot complete a decision within a block at all.

We therefore state the validity condition of the design equation explicitly:

$$
K < B/2. \tag{16}
$$

Equation (16) is not an empirical fit either; it follows from the same accounting as Proposition 1, and it is the practical constraint a designer faces when choosing a recovery budget.

## 6.7 Robustness to the full specification

The results above were obtained with the full specification of the unit: learnable per-channel thresholds $\theta_{\mathrm{on}}, \theta_{\mathrm{off}}$ with a soft ordering constraint, a learnable slow weight $w_s$, and per-trial rewards. Table 5 compares four variants.

**Table 5.** Robustness to the full specification (three seeds).

| Gate | Reward granularity | Accuracy |
|---|---|---|
| Leaky | per block | 0.492–0.519 |
| Leaky | per trial | 0.752 |
| Latch | per block | 0.856–0.862 |
| Latch | per trial | 0.856–0.862 |

Two observations are worth recording. First, the latch is insensitive to reward granularity — both variants give $0.86$ with stable per-block accuracy — whereas the leaky gate degrades further under the full specification ($0.49$ versus $0.68$ in the simplified version). Learnable per-channel thresholds make the leaky gate change *faster*, which moves it further into the unstable regime of Section 5; the failure is therefore not an artefact of our simplification but is amplified by the full specification. Second, the small difference between the $0.86$ here and the $0.875$ predicted by (4) at $K=B/8$ comes from the sample-level counter, which fires a fraction of a block later than the block-level counter used in Section 6.5.

## 6.8 Comparison with gated baselines

Table 6 places the latched unit beside three controls on the binary rule-switching task, under identical protocols and budget.

**Table 6.** Main comparison on the binary rule-switching task (three seeds; parameter counts include the readout).

| Model | Accuracy | Parameters |
|---|---|---|
| MLP (no gate) | 0.469–0.485 | 4,290 |
| GLU | 0.470–0.478 | 8,450 |
| LSTM-controlled gain | 0.510–0.513 | 5,587 |
| **HSG latch (ours)** | **0.844–0.846** | 4,291 |

The latched unit is the only model that tracks the rule. The GLU cannot, because its gate is a function of the current input and carries no state. The LSTM controller has state but does not learn to use it: twelve configurations (learning rate, hidden size, truncation window) all landed between 0.510 and 0.512, and a gate that flips a binary state on a noisy reward is evidently hard to discover by gradient descent, while the counter implements it directly. We regard this as a robust negative result for the learned controller rather than as under-training (§8.3).

## 6.9 Summary of the section

- A leaky slow state cannot hold a decision: it resets when performance recovers, giving a reproducible period-2 orbit.
- Replacing leaky integration with an integrate-and-fire counter, preceded by a static warm-up, yields a gate that holds.
- Under the involution assumption the unit obeys an exact design equation, $T_{\mathrm{rec}} = K$ and $\mathrm{Acc} = 1-K/B$, valid for $K < B/2$.
- The equation is a design rule, not a discovery: its content is the assumption, and Section 7 shows what happens when the assumption fails.


---

# 7. When the gate can work at all: realizability, absorption, and the ten-class control

*(draft for Neurocomputing submission — v0.1)*

Section 6 established that the latched unit can hold a decision and that its recovery time is a design parameter. Both statements were conditional on an assumption — that the rule change is a sign inversion — and we deliberately deferred its justification. This section supplies it. We show that the gate's action is a label involution only for binary tasks (Lemma 1), that a gate which does not change is absorbed by the readout and therefore cannot matter, and that a gate which changes too often destroys the representation. Together these give a three-item checklist for deciding whether a gain-inversion gate is the right component for a problem.

## 7.1 Realizability

The gate acts on the hidden layer by elementwise multiplication, $h \mapsto (1+\alpha p)\odot h$, and the readout is linear, $z = W_o h + b_o$. With $\alpha = -2$ and $p \in \{0,1\}^n$ the action on the logits is

$$
z \;\mapsto\; -z + b_o' .
\tag{17}
$$

Because the softmax is shift-invariant, the additive term does not affect the decision, and we may study the map $T: z \mapsto -z$ on the logits.

> **Lemma 1.** *The map $T(z) = -z$ induces a permutation of the predicted labels if and only if the number of classes is $K = 2$. For $K \ge 3$ no permutation $\pi$ satisfies $\arg\max(-z) = \pi(\arg\max z)$ for all $z$.*

*Proof.* For $K=2$ the predicted label is $\mathbb{1}[z_1 > z_0]$, and $\arg\max(-z) = 1 - \arg\max(z)$: negation swaps the two labels, which is an involution.

For $K \ge 3$, negation maps the region where class $k$ is most likely onto the region where $k$ is *least* likely, i.e. $\arg\max(-z) = \arg\min(z)$. Fix $k_1 \ne k_2$. Choose $z$ with $\arg\max z = k_1$ and $\arg\min z = k_2$; then $T$ maps a prediction of $k_1$ to $k_2$. Choose $z'$ with the same $\arg\max z' = k_1$ but $\arg\min z' = k_3 \ne k_2$; then $T$ maps the same prediction $k_1$ to $k_3$. A permutation would have to map $k_1$ to both $k_2$ and $k_3$, which is impossible. $\square$

Lemma 1 is the precise form of the intuition that a gain-inversion gate can "flip" a binary decision and nothing more. It also disposes of a natural but incorrect hope: that a per-channel gate could implement a richer label permutation. A per-channel gain produces a *diagonal* linear map on the hidden layer, which the linear readout can undo (see §7.2); the only non-redundant action it has is the global sign inversion, and that action is exhausted by Lemma 1.

Two consequences follow immediately.

- **Binary rule switching is the only task family in which the gate can be, by itself, a rule switch.** This is the family used throughout Sections 4–6.
- **On a ten-class task no rule expressed as a label permutation is realizable.** A gate that fires there does not switch rules; it perturbs the representation.

## 7.2 Absorption: a stationary gate cannot matter

Suppose the gate is held at a fixed value $\bar p$ — either because it never fires, or because it fired once and stayed. The hidden layer is then multiplied by the fixed diagonal matrix $D = \mathrm{diag}(1 + \alpha \bar p_i)$. Since $\alpha = -2$ and $\bar p_i \in \{0,1\}$, every diagonal entry is either $1$ or $-1$, so $D$ is invertible. The readout can therefore absorb it exactly:

$$
z = W_o D\, h + b_o = (W_o D)\, h + b_o .
\tag{18}
$$

Equation (18) is the formal statement of a simple fact: **a gate that does not change is a reparameterization, not a computation.** It cannot alter the function class that the network can represent; at most it slows optimisation, because the readout has to re-fit.

We verified (7) on ten-class MNIST under a matched protocol (20,000 training images, two epochs, identical optimiser and schedule).

**Table 7.** Ten-class MNIST under four gate regimes (matched protocol: 20,000 images, two epochs).

| Gate regime | Test accuracy |
|---|---|
| Gate never fires ($p \equiv 0$) | 0.920 |
| Fixed mask, uniform ($\bar p_i = 1$ for all $i$) | 0.920 |
| Fixed mask, 50% heterogeneous | 0.920 |
| Mask resampled every batch | 0.156 / 0.281 |

The first three rows are identical to the third decimal. A fixed gate — uniform *or* heterogeneous — is invisible to the network, exactly as (7) predicts. When the gate is instead forced on from initialisation and the readout must re-fit from scratch, we observe 0.902 against a 0.952 baseline at five epochs: a transient optimisation cost, not a representational limit, and it disappears as training proceeds.

This result corrects a natural but wrong reading of our earlier experiments. A heterogeneous gate is not inherently destructive; what is destructive is a heterogeneous gate that *keeps changing* — the fourth row.

## 7.3 Non-stationarity, and why it is the real constraint

The fourth row of the table above is the failure mode. If the mask is resampled every batch, the function computed by the network changes on the same timescale as the weights that must learn it. The readout is chasing a moving target, and training does not converge: accuracy falls to $0.16$–$0.28$, below the $0.10$ prior in some runs and never recovering.

Section 5 quantified this. Sweeping the update period $T$ from one batch to a full epoch, accuracy rises monotonically from $\approx 0.2$ at $T \le 20$ to $0.79$ at $T = 160$ and $0.92$ for a fixed mask (Figure 2). The gate must therefore be *slower than the learner*. The non-monotonicity at $T=1$ — where accuracy recovers slightly to $0.37$ — is itself informative: at that rate the mask is effectively averaged out, and the network settles into a mask-insensitive solution. It is not a regime one would choose.

Lemma 1 and the phase diagram together account for every regime we observed:

**Table 8.** Regime map. The upper-right cell is the unit of Sections 4–6; the lower-right cell is the failure of Section 5.

| | gate does not change | gate changes rarely | gate changes every batch |
|---|---|---|---|
| **binary, sign-inverting rule** | absorbed (0.92 in the ten-class analogue) | **works: $T_{\mathrm{rec}} = K$** | unstable |
| **ten-class, label permutation** | absorbed (0.920) | not realizable; no benefit | destructive (0.16–0.28) |

The upper-right cell is the unit of Sections 4–6. The lower-right cell is the failure we spent most of Section 5 on. The left column is a reparameterization.

## 7.4 The ten-class control

We ran the ten-class task as a deliberate negative control. Following Lemma 1, no label permutation of ten classes is realizable by the gate, so the only question is what a firing gate does. Two answers were possible: it might be inert (absorbed) or destructive. Table 7 shows that it is inert when stationary and destructive when non-stationary, and that the destructive case is a timescale effect rather than a symmetry effect.

This control matters for how the paper should be read. It would be easy to summarise our results as "the unit does not work on ten-class problems". That summary would be wrong in an important way: the unit is *not applicable* there — Lemma 1 says no gain-inversion gate can implement a ten-class rule permutation, so the absence of a benefit is a statement about the task, not about the gate. What the gate does on such a task depends entirely on how fast it moves, and that is an engineering choice.

## 7.5 A three-item checklist

The results of Sections 5–7 reduce to three questions, in order. We recommend them as a checklist before adding a slow-state gate to a model.

1. **Is the rule change a sign inversion?** By Lemma 1 this requires a binary decision, with the two rules related by $z^{(B)} = -z^{(A)} + c$. If not, the gate cannot express the change and should not be used.
2. **Is the gate rare?** Its update period must be well above the readout's adaptation timescale (§5). A gate that moves with the learner destroys the representation.
3. **Is the recovery budget feasible?** Choose $K < B/2$ so that the counter can both accumulate and pay off within a block (§6.6).

If all three hold, the unit behaves as an integrate-and-fire decision element with a predictable recovery time. If any fails, the gate is either inert or harmful, and no amount of tuning changes that.

## 7.6 Summary of the section

- A gain-inversion gate induces a label permutation only for binary tasks; this is exact, not approximate (Lemma 1).
- A gate that does not change is absorbed by the linear readout and cannot affect what the network computes. Empirically, fixed masks — uniform or heterogeneous — leave ten-class accuracy unchanged at 0.920.
- The only destructive regime is a gate that changes on the timescale of learning, and that is governed by the phase diagram of Section 5, not by the task's label structure.
- The three conditions above are necessary and, in our experiments, sufficient.


---

# 8. Discussion

*(draft for Neurocomputing submission — v0.1)*

## 8.1 What the two conditions mean in practice

Sections 6 and 7 reduce the design question to two properties that can be checked before a single training run.

The first is **realizability**. A gain-inversion gate can implement a rule change only when that change is an involution of the predicted labels, which by Lemma 1 means a binary task with $z^{(B)} = -z^{(A)} + c$. This is a property of the task, not of the gate, and it can be read off the data: if the two rules are related by a sign inversion on the logits, the gate can express the change; otherwise it cannot, and no amount of training will make it.

The second is **timescale**. The gate must be much slower than the learner: its update period has to exceed the readout's adaptation time, which is measurable in a short perturbation run (§5.3). A gate that moves with the learner does not merely fail to help — it prevents learning altogether.

If both hold, the recovery time after a switch is a design parameter, $T_{\mathrm{rec}} = K$, and the accuracy cost is $K/B$. A designer can therefore choose the recovery budget directly, with the constraint $K < B/2$.

We expect the second condition to be the more useful of the two in practice, because it is invisible unless measured. A gate that is too fast looks, in a training curve, like a model that will not converge — and the natural response is to tune the learning rate or add capacity. The phase diagram says neither will help.

## 8.2 Relation to the biology

The unit was motivated by plateau potentials in layer-5 pyramidal neurons [27]: a thresholded, slowly integrating dendritic state that modulates a fast somatic pathway and is terminated by inhibition [1,2]. Two features of that literature shaped the design. First, the plateau is *thresholded* — it is all-or-none, not graded — which is the origin of the discrete gate. Second, its termination is *asymmetric*: the same inhibition that has no effect before a plateau has a large effect once it is established, which is the origin of the hysteresis.

We stop short of claiming a model of the plateau, for a specific reason. In the unit studied here the self-sustaining term is zero: the state is held by a counter, not by its own dynamics. A plateau potential holds itself up. Our latch is therefore a functional analogue — a decision that persists — rather than a mechanism, and §3.7 says so explicitly. Adding the self-sustaining term ($\gamma > 0$) is a natural extension, but our pilot experiments did not produce a stable gate: accuracy fell monotonically as $\gamma$ increased (0.66 at $\gamma=0$, 0.51 at $\gamma=0.03$). The reason is visible in Eq. (3): the self-sustaining term raises the equilibrium of the *failing* state to $\sigma(-w_s) + \gamma/\lambda$, which makes the gate harder to release, not easier. We therefore report the self-sustaining variant as an open question rather than a result.

## 8.3 Limitations

We list the limitations that a reviewer should weigh, in decreasing order of importance.

**The working regime is supported by one task family.** By Lemma 1 the gate can only switch binary rules, so the positive evidence comes from a single kind of task. The ten-class experiments establish what the gate *cannot* do, not that the binary result generalises. A second binary dataset, ideally from a different modality, would strengthen §6 considerably and is the first thing we would add.

**The models are small.** Hidden layers of 64–128 units and single-layer readouts. Whether the design equation survives at larger widths, or with convolutional or attention backbones, is untested. We see no reason for the recovery-time argument to break — it is an accounting identity on the counter — but the absorption argument (§7.2) depends on a linear readout and would need re-examination for a nonlinear one.

**The design equation assumes an exact inverse and a saturated readout.** Assumption (A1) holds cleanly only when the two rules are exact inverses and the model is confident. For noisy or partially overlapping rules the recovery time should be longer than $K$, and we have not characterised the degradation.

**The self-sustaining variant is not evaluated.** As above, $\gamma > 0$ behaved poorly in pilot runs, and the claim that it is *not* needed rests on the latch working without it.

**The LSTM baseline may still be under-tuned.** Twelve hyperparameter configurations (learning rate, hidden size, truncation window) all landed between 0.510 and 0.512, which we read as a robust negative result. But we did not search over architectures, and a reviewer could reasonably ask for an LSTM with a different inductive bias.

**Only one seed count per experiment.** Five seeds for the design equation and the 2×2 boundary, three for the phase diagram and the full-specification comparison. The effect sizes are large relative to the seed variance, but the tables are not uniformly powered.

## 8.4 What should transfer beyond this unit

The specific unit is narrow, but two of the results are not.

The **absorption argument** applies to any module inserted between a hidden layer and a linear readout: if the module's output is a fixed invertible linear map of the hidden layer, the readout can undo it. A stationary gate, a fixed mask, or a constant scaling are all reparameterizations. This is worth stating because such modules are often evaluated only in their stationary regime, where they cannot do anything.

The **timescale requirement** applies to anything that changes the *function* during training — gating, routing, expert selection, thresholded memory writes. In each case the relevant quantity is the ratio between the module's update period and the learner's adaptation time, and in each case the ratio is measurable. We would expect a phase diagram of the kind in Fig. 2 to be informative for mixture-of-experts routing, where the router is typically updated every step and the experts are updated continuously [28,29].

The **methodological recommendations** of §3.6 transfer directly: report per-block accuracy for stateful modules, instrument the gate (trigger rate, flips per block, gain drift), and verify that the state is held before computing any recovery-time metric. In our own experiments the naive metric was misleading by a factor of five (§4.2).

## 8.5 On reporting a bounded result

This paper reports a component that works in a narrow regime and fails outside it, with the boundary stated as a checkable condition. We think this is the appropriate form for work on architectural components, for two reasons.

First, the alternative — reporting the favourable regime and leaving the rest to the reader — produces units that are adopted and then quietly abandoned. The failure modes we document here (oscillation, collapse under fast updating) are not specific to our unit; they are the two ways a stateful gate can fail, and a paper that reports only the working case would not warn anyone about them.

Second, a bounded result is more useful to a designer than an average. Knowing that the gate is absorbed on ten-class tasks and destructive under fast updating tells a practitioner when *not* to use it, which is the decision they actually face.

---

# 9. Conclusion

We studied a slow-state gated unit whose state is thresholded and hysteretic, and asked when such a unit can help a network adapt to a change of rule.

The answer has two parts.

**It cannot hold a decision by integrating a reward continuously.** A leaky slow state resets itself as soon as the gate fixes the error that opened it, and the closed loop settles into a reproducible period-2 oscillation. Replacing the leaky integrator with an integrate-and-fire counter — with an explicit reset, so that the gate has a refractory period — removes the oscillation. Preceded by a short warm-up in which the gate is inert, the latched unit holds its state, and its recovery time obeys an exact design equation, $T_{\mathrm{rec}} = K$ with accuracy $1 - K/B$, verified for $K$ from 2 to 16 across five seeds and failing at $K = B/2$ as the accounting predicts.

**It can only be useful when the rule change is an involution.** A gain inversion acts on the logits as $z \mapsto -z$, and this induces a permutation of the predicted labels if and only if the task is binary. On a ten-class task the gate cannot express the change; if it is held fixed it is absorbed by the readout and has no effect, and if it changes on the timescale of learning it destroys the representation.

These two results combine into a single practical statement, which we offer as the paper's takeaway: **a slow gate must be slow in two senses.** Its state must persist — it must not reset itself — and its decisions must be rare — they must occur on a timescale well above the learner's. A gate that satisfies neither, or only one, does not degrade gracefully. It oscillates, or it prevents learning.

We close with the boundary rather than the result, because the boundary is what a designer needs. Before adding a thresholded state to a model, three questions are worth asking: is the change it is meant to track an involution; is it rare; and is the recovery budget consistent with the block it operates in. If all three answers are yes, the unit behaves as an integrate-and-fire decision element with a predictable cost. If any is no, the component is either inert or harmful, and tuning will not change that.

---
