# Slow gates need slow updates: timescale separation in hysteretic slow-state gated units

**Xiaojing Liu**$^{a,*}$, **Wenchao Sun**$^{b}$, **Song Wang**$^{b}$, **Fang Chen**$^{b}$

$^{a}$ School of Physics and Information Science, Shaanxi University of Science and Technology, Xi'an, Shaanxi, 710021, China

$^{b}$ Northwest Institute of Mechanical and Electrical Engineering, Xianyang, Shaanxi, China

$^{*}$ Corresponding author. E-mail: liuxiaojing@sust.edu.cn

*Manuscript draft v0.4. Equation, figure and table numbers are global and follow order of appearance. Supplementary material accompanies this manuscript (Tables S1, S2).*

## Abstract

Gated units that hold a state across trials are attractive because they promise adaptation to a changing rule without retraining. We take a minimal instance, in which a thresholded slow state inverts the gain of a hidden layer, and ask when such a gate can work at all. Its natural formulation fails twice. A leaky integrator cannot hold the gate closed, because the gate's own success removes the evidence that opened it, and the loop settles into a period-2 oscillation. A gate updated on the learning timescale is worse: the target moves under the learner and training collapses. Both failures disappear when the leaky state is replaced by an integrate-and-fire counter with an explicit reset. The recovered unit is insensitive to reward noise, its accuracy changing by 0.006 under 30% corruption, though it is sensitive to state noise, where a 1% rate of spontaneous flips costs 0.046. Its recovery time is predictable: $T_{\mathrm{rec}} = K$, with block accuracy $1 - K/B$ in the saturated regime. We verify this for $K = 2$ to 16 and three block lengths, and locate the breakdown at $K = B/2$. A gain inversion implements a rule change only when the task is binary. On four datasets, three backbones and a ten-class control, the gate recovers about 93% of the gain that an oracle obtains by being told when the rule changes, and it is neutral on shifts that are not inversions.



**Keywords:** slow-state gating; hysteresis; timescale separation; non-stationary learning; continual learning; neuromorphic computing 

**Highlights**
- A leaky slow state cannot hold a decision; the gate resets on success.
- Gates that update as fast as the learner destroy training.
- An integrate-and-fire counter holds the state, with recovery time equal to $K$.
- Gain inversion implements a rule change only for binary tasks.
- Accuracy equals $1-K/B$; the design equation fails at $K = B/2$.

---

# 1. Introduction

A network that has learned a rule is not usually asked to keep it forever. Rules change: a classification criterion is revised, a controller switches mode, a task is resumed after an interruption with a different convention. Retraining is the standard answer, and it is a poor one when the change is small, frequent, or must be handled within a session. What one wants instead is a component that notices the change, holds a decision about it, and lets the rest of the network adapt around that decision. A slow state is the natural candidate. If a small set of variables integrates evidence over trials, crosses a threshold, and then persists, the network can treat the resulting state as a context signal: the fast pathway keeps its weights, and only the interpretation of its output changes. The idea has a biological precedent — plateau potentials in pyramidal neurons [1,2] are thresholded, persist for hundreds of milliseconds, and modulate a fast somatic pathway — and it has an engineering precedent in the threshold-switching behavior of emerging memory devices [3,4]. This paper is about the gap between that idea and a working component. We study a minimal instantiation, which we call a hysteretic slow-state gate: a slow state integrates a scalar reward, a per-channel hysteresis decides when the state has crossed, and the resulting binary gate inverts the gain of a hidden layer. The unit is small enough to analyze and strong enough to have a definite failure mode. Our question is not whether it can be made to work on a benchmark, but when it can work at all, and what it costs when it does.

## 1.1 Three things a gate must do

A gate that reacts to a change of rule must do three things, and they are in tension. It must **detect** the change. This is the easy part: any integrator of errors will drift when the rule changes, and crossing a threshold is a matter of choosing one. It must **hold** the decision. This is harder than it looks. The evidence that opens a gate is the model's own error, and opening the gate is supposed to remove that error. A gate that integrates its evidence continuously therefore destroys its own justification: once the error is fixed, the integrator returns to where it started and the gate closes again. It must release at the right time and not before. A gate that never changes is not a gate; but a gate that changes whenever the evidence fluctuates subjects the network to a function that moves as fast as the weights that must fit it. Our two failure modes correspond to the last two requirements, and they are independent. Section 4 shows that the leaky gate fails at holding: it produces a reproducible period-2 oscillation, with per-block accuracy alternating between ceiling and chance (overall 0.75 on a binary rule-switching task, against 0.47 without a gate). Section 5 shows that a gate which holds its state and still changes too often fails at releasing: on a ten-class task its accuracy collapses to 0.18–0.22, and the collapse is governed not by the task's label structure but by the ratio between the gate's update period and the readout's adaptation time.

## 1.2 What we propose

Both failures have the same remedy in outline: separate the timescale of the decision from the timescale of the evidence. We replace the leaky integrator with an integrate-and-fire counter (errors accumulate, a threshold flips the gate, and the counter resets, giving the gate a refractory period) and we optionally precede adaptation with a short warm-up in which the gate is inert and the readout learns the base mapping. The resulting unit holds its state. On a binary rule-switching task it reaches 0.864 against 0.542 for an ungated network at the default learning rate and 0.785 at a tuned one; an oracle that knows where the rule changes reaches 0.921, so the self-contained detector recovers about 93% of the oracle gain (Section 6, Figure 8). More usefully, its recovery time is predictable: after a rule switch, it takes exactly $K$ trials to recover, where $K$ is the counter threshold, and the block accuracy is $1 - K/B$. We verify this design equation for $K = 2 \ldots 16$ over five seeds and across block lengths $B \in \{20, 40, 80\}$, with standard deviations below 0.02, and identify where it breaks ($K = B/2$).

## 1.3 Where the gate can work at all

The design equation is conditional, and the condition turns out to be sharp. A gain inversion acts on the logits as $z \mapsto -z$; this induces a permutation of the predicted labels if and only if the task is binary. For more than two classes, negation maps the most likely class to the least likely one, which is not a rule change at all. Two consequences follow, and we verify both. A gate that does not change is **absorbed**: because the readout is linear, a constant diagonal gain can be undone exactly, so a stationary gate is a reparameterization rather than a computation. On ten-class MNIST a fixed gate (uniform or per-channel) leaves accuracy at 0.920, identical to the same network with no gate under the matched protocol. A gate that *does* change, on a task where the change is not an involution, is **not applicable**. This is a statement about the task, not a defect of the gate, and the distinction matters for how our results should be read: the ten-class experiments are a control, not a failure.

## 1.4 Contributions

Hysteresis, thresholding, counters and gain modulation are all old, and we cite the work that introduced each. What we study is what happens when they are combined into a gate that has to make a decision and hold it. The paper makes four claims, each stated as a property of such a gate. 1. Two failure modes, with distinct signatures. A leaky slow state is self-defeating: the gate's own success removes the evidence that opened it, and the loop settles into a period-2 oscillation. A gate that changes on the learning timescale makes the objective non-stationary and prevents training. The causes differ, and fixing one does not fix the other (Sections 4 and 5). 2. A criterion that can be measured. What matters is not the speed of the gate but its ratio to the readout's adaptation time, which we measure at 30 to 40 batches. Recovery sets in when the gate's update period approaches that value, so the number can be obtained from one short perturbation run rather than by tuning (Section 5.4). 3. A detection budget. An integrate-and-fire counter with an explicit reset holds the gate, and its recovery time obeys $T_{\mathrm{rec}} = K$ with accuracy $1 - K/B$ for $K < B/2$ in the saturated regime. The $K$-dependence is definitional, and we say so. The accompanying decomposition is not: with the same detector, replacing the sign flip by a reset of the readout changes accuracy by 0.03 (0.864 against 0.838), while an oracle that knows where the boundaries fall reaches 0.921. A self-contained detector therefore recovers about 93% of the oracle's gain without being told when the rule changes. The margin over a carefully tuned ungated network is 0.08, not 0.32 (Section 6). 4. A boundary that can be checked before training. A gain-inversion gate induces a permutation of the predicted labels if and only if the task is binary (Lemma 1). On a ten-class task the gate is either absorbed by the readout, at 0.941 against 0.942 with a nonlinear readout, or destructive if it changes too quickly. On rotated and permuted MNIST it is neutral or slightly harmful (Section 7). We claim novelty for the combination of these claims and for the numbers attached to them, not for the components. Where a result follows from a definition, we say so; where the evidence covers a single task family, we say that too.

## 1.5 Scope and organization

The paper is a characterization, not an architecture proposal. We do not claim state-of-the-art results, and the models are deliberately small (64 to 128 hidden units) so that the dynamics can be observed rather than inferred. The unit is not a model of the cortical plateau potential: the self-sustaining term is set to zero, and the persistence in our design comes from a counter rather than from the state itself (Section 3.7, Section 8.2). Inputs are static vectors; there is no spike coding and no within-trial dynamics. Section 2 situates the work in four literatures. Section 3 defines the unit, the three gate variants and the evaluation protocol, including the health checks that we found necessary. Section 4 analyzes the first failure, Section 5 the second, Section 6 the fix and its design equation, and Section 7 the realizability boundary. Section 8 discusses implications, relation to the biology, and limitations; Section 9 concludes. Our takeaway is deliberately narrow and, we hope, portable: a slow gate must be slow in two senses. Its state must persist (it must not reset itself) and its decisions must be rare — they must occur well above the learner's timescale. A component that satisfies neither, or only one, does not degrade gracefully. It oscillates, or it prevents learning.

---

# 2. Related work

Four literatures bear on this paper: gated and slow-state units, hysteresis in neural models, adaptation at test time, and timescale separation in learning. We take them in turn and state, for each, what this paper does and does not claim relative to it.

## 2.1 Gated and slow-state units

Gating is the standard mechanism by which a recurrent network controls its own state. The LSTM [5] and the GRU [6] use input, forget and output gates to decide what to write, keep and read; the gated linear unit [7] and its variants [8] apply the same idea to feed-forward layers, multiplying one linear projection by a sigmoid of another. In all of these the gate is a *learned continuous function of the current input*; it has no state of its own and no threshold. Two recent lines add a state to the gate, both in spiking networks. LT-Gate [9] is a neuron model in which each unit tracks its input on a fast and a slow timescale in parallel and a learned gate locally adjusts the influence of the two; it is aimed at continual learning on neuromorphic hardware and is evaluated on retention and spiking accuracy. DMP [10] gives each layer of a spiking network a compact low-dimensional state that summarizes recent activity and is reinjected to modulate spiking dynamics, with an accompanying near-memory-compute design. Both are genuine slow states, and in both the gate is a continuous function of that state: it can be anywhere between fully open and fully closed. Neither is evaluated as a decision that must be held, and neither reports a failure mode. The unit studied here differs in one respect that turns out to matter, and the difference is the subject of the paper: its gate is **discrete and hysteretic**. We also differ in the kind of claim we make. Both [9] and [10] argue that their gate *helps*; we ask *when a gate of this kind can work at all*, and we report the answer as a boundary rather than a benchmark gain. The state must cross an upper threshold to open and a lower threshold to close, and between the thresholds it holds its previous value. This is what makes the unit capable of "deciding" rather than "modulating", and it is also what makes it fragile: the discrete transition has to happen at the right time, and the state has to hold afterwards. Sections 4–7 are about those two requirements. We do not claim that a hysteretic gate is generally better than a continuous one. Our results say the opposite in an important sense: on a ten-class task the gate is absorbed by the readout and contributes nothing (Section 7.2), and even where it works, it works only under an involution condition (Section 7.1). What we contribute is the characterization. A third line studies gating as the mechanism by which a network segments a stream of experience into tasks. Can et al. [11] analyze the spectrum of the state-to-state Jacobian in GRUs and LSTMs and show that gates create slow modes and control the complexity of phase space, which is part of why they improve trainability. Sandbrink et al. [12] show that in a linear gated network with fast, non-negative and bounded gates, gradient descent produces modules for the tasks encountered and a gate layer that selects among them, and that switching accelerates with longer curriculum blocks. Liu and Wang [13] model internally guided task switching as gating between subspaces of a recurrent network. These results are the positive counterpart of ours: they show that gates *can* implement task switching when they are continuous and learned, whereas we ask what happens when the gate is discrete and updated too often. The two accounts converge on one point (the timescale of the gate relative to the network matters) approached from success in their case and from failure in ours.

## 2.2 Hysteresis and bistability

Hysteresis is a standard ingredient in neuron models — adaptive thresholds, spike-frequency adaptation [14], and bistable membrane models all use a state-dependent threshold — and it has been in network models for as long as it has been in single neurons: Wang and Ross [15] showed that hysteretic threshold elements improve the capacity and noise robustness of associative memory — and in control theory it is the canonical way to prevent a switch from chattering around a decision boundary [16]. In machine learning it appears mostly as an implementation detail (e.g. hard thresholds with straight-through estimators) rather than as a modeling choice. Our use is closer to the control-theoretic one: the hysteresis band exists to make the gate's state persist against noise in the evidence. Section 4 shows that hysteresis alone is not enough for persistence, because the *evidence* can reverse even when the noise does not: once the gate has fixed the error that opened it, the leaky state drifts back and the gate closes again. What is needed is a state that does not integrate the reward continuously — which is why Section 6 replaces the leaky integrator with a counter.

## 2.3 Adaptation at test time and continual learning

A network that must adapt to a change of rule without retraining is a test-time adaptation problem. The standard approaches adjust normalization statistics or a small set of parameters using a self-supervised objective [17], or protect important weights against interference [18,19]. These methods assume the *input distribution* shifts while the task stays fixed. Our setting is the dual: the input distribution is stationary and the *label rule* changes. That distinction matters for what a solution can look like. Test-time adaptation can rely on the model's own predictions being mostly right, because the shift is in the inputs; a rule change makes the model's predictions systematically wrong exactly when adaptation is needed. This is why the unit in this paper cannot use a self-supervised signal, and why the reward signal (and its granularity) becomes a design variable (Section 6.7). Memory-augmented networks [20–23] address a different problem again: storing knowledge across tasks. The slow state here stores a single bit (which of two rules is currently in force) and the paper is about when that bit can be set correctly and kept, not about what to store. Continual learning provides the vocabulary and the benchmarks for this setting. Catastrophic forgetting was characterised early [19,24], and its standard remedies (regularisation [18,25], replay, and dynamic architectures) are surveyed in [26,27]. Protocol matters as much as method: whether a task boundary is known, and whether task identity is available at test time, changes what a method can do [28,29]. The unit here assumes the hardest of these settings: boundaries are unknown and only a scalar reward carries information about them, which is the assumption that classical online learning treats formally [30].

## 2.4 Timescale separation

Two-timescale stochastic approximation [31] is the classical analysis of systems in which one variable adapts much faster than another; the fast variable is assumed to track its equilibrium while the slow one moves. Deep learning makes implicit use of the same idea whenever a target network, a slowly updated teacher, or a frozen encoder stabilizes training. Section 5 makes the requirement explicit and quantitative for our setting. If the gate changes on a timescale comparable to the readout's adaptation time, the learning problem becomes non-stationary *by construction* and training fails. The phase diagram of Figure 3 is, in effect, a measurement of the timescale separation that the unit requires, and the adaptation time $\tau_{\mathrm{adapt}}$ is the quantity that must be measured before the gate's update period can be chosen. What is specific to this paper is that the requirement is *measured* for the unit rather than assumed: $\tau_{\mathrm{adapt}}$ is obtained from a short perturbation experiment (Section 5.3), and the result is used as a design constraint (a minimum update period) rather than as a training heuristic.

## 2.5 Neuromorphic implementation

A thresholded, hysteretic, non-volatile state is the natural operating regime of several emerging devices: Mott and diffusive memristors exhibit threshold switching with hysteresis, and hybrid CMOS–memristor circuits can hold a state between switching events without power. Recent demonstrations of reconfigurable spiking neurons from threshold-switching devices [3] and of online decoding with memristive arrays [4] suggest that the "non-volatile slow state plus volatile fast pathway" division assumed here is physically realizable. We make no device-level claim: the paper contains no circuit simulation, and the mapping from the counter to a physical device is not developed. We did, however, inject the device's non-idealities into the model (Supplementary Section S3). The result is informative: gain error and switching stochasticity cost less than 0.005 each, whereas a spontaneous flip of the held state costs 0.046 per percent and is the binding constraint. A device therefore needs a state that *stays*, not one that switches precisely. The connection is stated as motivation only, and a device-level treatment is left to future work. We flag it because a reviewer may reasonably ask why a discrete state with an explicit reset should be *easier* to implement than a leaky one. The answer is that an integrate-and-fire counter with a refractory period is the canonical behavior of a threshold-switching device, whereas a leaky integrator with a learnable gain is not.

## 2.6 Positioning

The paper is not a new architecture proposal, and we do not claim state-of-the-art results on any benchmark. Its claims are of a different kind: 1. A stateful gate has two failure modes that are independent of each other, and both are reproducible and explainable (Section 4, Section 5).
2. A minimal modification (a counter with an explicit reset) removes both, at the cost of one hyperparameter, and yields an exactly predictable recovery time (Section 6).

3. The gate's applicability is bounded by a realizability condition that can be checked before training (Section 7). Taken together these turn a component that is usually added on the strength of a biological analogy into one that can be specified, instrumented and bounded.

That, rather than a benchmark number, is what we take to be the contribution.

---

# 3. The unit, the variants, and the protocol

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

![Figure 1](out/fig_schematic.png)

**Figure 1.** The unit. A fast pathway produces $u_t$; a binary gate inverts its gain; a linear readout produces the logits. The gate is driven by a slow state, in two variants: the leaky integrator of Eq. (3) and the counter latch of Eqs. (5)–(6). The gate multiplies the *post-activation* hidden layer. This placement matters: because the readout is linear, a constant gate is absorbed exactly (Section 7.2), and the only non-redundant action the gate can have is a change. Two consequences follow, and we adopt both as design decisions rather than accidents. - **The gate is global.** $\alpha$ is a scalar, so the gate either inverts the whole hidden layer or leaves it alone. A per-channel gain would be an arbitrary diagonal matrix, which the readout absorbs; it would add parameters without adding expressivity. Lemma 1 in Section 7.1 makes the same point from the label side: a global inversion is the only gain action that can implement a rule change.
- The useful value of $\alpha$ is $-2$. With $p = 1$ the layer is multiplied by $-1$; with $p = 0$ it is unchanged. Intermediate values are representable but, as we show in Section 6, they only slow the readout's compensation. Everything that the unit *does* therefore resides in how $p_t$ is generated. The three variants below differ only there.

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

All three quantities $w_s$, $\theta_{\mathrm{on}}$, $\theta_{\mathrm{off}}$ are learnable; the thresholds are initialized from the empirical quantiles of $s$ during a short warm-up, and a soft penalty keeps $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$. A trial is one batch of 64 examples (Section 3.5), and the reward is defined per trial, $r_t = +1$ for a majority-correct trial and $-1$ otherwise; Section 6.7 reports the variant in which it is defined per example instead. Equation (4) is the "leaky" variant. Sections 4 and 6 argue that it cannot hold a decision, and replace it with a counter.

## 3.3 Three gate variants

**Table 1.** The three gate variants.

| Variant | Gate | State | Used in |
|---|---|---|---|
| **No gate** | $p_t \equiv 0$ | none | baseline throughout |
| **Leaky** | Eq. (4) with Eq. (3) | continuous, resets on recovery | Section 4, Section 5 reference |
| **Latch** | counter, Eq. (5)–(6) | discrete, holds until reset | Section 6, Section 7 |
The latch replaces (3)–(4) with an integrate-and-fire counter [32] $c_t$ and an explicit flip:

$$
c_t = \max\!\left(0,\; c_{t-1} + 2e_t - 1\right),
\tag{5}

$$

$$
p_{t+1} = \begin{cases} 1 - p_t, & c_t \ge K,\\ p_t, & \text{otherwise},\end{cases}
\qquad c_t \leftarrow 0 \text{ on a flip},
\tag{6}

$$

where $e_t = 1$ for a failed trial (accuracy below 0.9) and $0$ for a good one, so that the counter rises by one on failure and falls by one on success, and $K$ is the threshold in trials. The threshold $K$ is the unit's only new hyperparameter, and Section 6 shows that it has a direct interpretation: it is the number of trials the unit spends recovering after a rule change.

## 3.4 Training

Two details are needed to train a discrete gate. Straight-through estimation [33]. The forward pass uses the hard gate (4); the backward pass uses a sigmoid surrogate centred between the two thresholds,

$$
\frac{\partial p}{\partial s} \;\approx\; \frac{1}{k}\,\sigma'\!\left(\frac{s - \bar\theta}{k}\right),
\qquad \bar\theta = \tfrac{1}{2}(\theta_{\mathrm{on}} + \theta_{\mathrm{off}}),
\tag{7}

$$

with temperature $k = 0.05$. The surrogate makes $w_s$ and the thresholds trainable even when the gate is far from switching; it does not make the gate's *behavior* continuous, which is the point of the discrete formulation. Truncated backpropagation through time. The slow state is unrolled for 10 trials and the graph is detached at the window boundary. Windows are processed in order, so the state itself is carried across windows even though the gradient is not. All models use Adam [34] with learning rate $10^{-3}$, batch size 64, and gradient clipping at norm 1.0. A two-phase schedule (warm-up with $p\equiv 0$ and no rule switches, then adaptation with switches and the gate enabled) is used wherever the latch is active; it is defined and justified in Section 6.3.

## 3.5 Tasks

Three tasks are used, deliberately chosen so that the realizability condition of Section 7.1 is satisfied in one case and violated in the others. - **T1, static ten-class.** MNIST [35], 50,000 training and 10,000 validation images (a split of the official training set, since the distributed test set was unavailable to us). No rule changes. Used as an entry ticket: the unit must not degrade a task it has no business improving.
- T2, binary rule switching. Handwritten digits, classes 3 and 8, augmented with Gaussian noise to 60,000 examples. The label is $y$ or $1-y$, switching every $B = 40$ batches. The two rules are exact inverses, so this is the favourable case of Section 7.1.
- T3, ten-class negative control. MNIST with a label permutation that no gain inversion can implement (Section 7.1). Used only to characterize what a firing gate does when it cannot express the required change. $B$ and $K$ are expressed in batches (of 64 examples) rather than in individual examples, because the reward is aggregated per batch in all reported runs unless stated otherwise. Section 6.7 reports the per-example variant and shows that the conclusions are unchanged.

## 3.6 Metrics

Accuracy is reported **per block**, i.e. the mean over the $B$ trials between two rule changes, because that is the interval in which the gate is meant to act. Section 4.2 explains why a global accuracy, or a "trials to recover" metric averaged over blocks, is misleading for an oscillating unit. Three health checks accompany every run, because a gate that does nothing produces clean-looking results: 1. **Trigger rate**: the fraction of trials with $p = 1$. A value at 0 or 1 means the mechanism was never exercised.
2. **Block flips**: the number of gate transitions per block. More than one means the state is not being held.
3. **$\alpha$ drift**: the learned value of $\alpha$. A gain that migrates towards 0 indicates that the optimizer is switching the mechanism off rather than using it. We adopted these checks after observing that the naive metrics can be satisfied by a unit in which the gate is inert (Section 4.2).

## 3.7 What the unit is not

Two claims are easy to attribute to a unit of this kind, and we do not make either. It is not a model of the cortical plateau potential. The unit is motivated by plateau potentials in layer-5 pyramidal neurons — a thresholded, slowly integrating state that modulates a fast pathway. But we set the self-sustaining term to zero (there is no $\gamma > 0$ in (3)), so the state cannot hold itself up; it holds only because the latch's counter does not leak. The relation to the biology is one of function, not of mechanism, and the term "plateau" is not used in this paper. **It is not a spiking unit.** Inputs are static vectors and trials are batched; there is no spike coding and no within-trial temporal dynamics. The time constant $\tau_s$ is expressed in trials, not in milliseconds. A spiking version is a natural extension but is not evaluated here, and none of our claims depend on it. What the unit *is*: a minimal testbed for a single question — when a state that persists across trials, and a decision that changes rarely, can help a network adapt to a change of rule. The answer, in short, is: only when the rule change is an involution, and only if the state is held and the decision is rare. Sections 4–7 establish each part of that answer.

---

# 4. Failure I: a leaky slow state cannot hold a decision

The unit studied in this paper was designed to solve a specific problem: a network that has learned a rule should be able to adapt when the rule changes, without retraining and without discarding what it learned. The slow state is the component that is supposed to make this possible — it accumulates evidence across trials, crosses a threshold, and holds the resulting decision while the fast pathway re-equilibrates. This section shows that the natural, leaky implementation of that idea does not hold anything. It oscillates.

## 4.1 Task and protocol

We use a binary rule-switching task built from handwritten digits (the `digits` dataset distributed with scikit-learn [36]; classes 3 and 8, augmented with Gaussian noise to 60,000 examples). Each trial presents one example; the label is either $y$ or $1-y$, and the rule flips every $B = 40$ batches. The two rules are exact inverses, so the task satisfies the realizability condition of Section 7.1 and is the most favourable setting the unit will encounter anywhere in this paper. The network is a one-hidden-layer MLP with $n = 64$ units, a per-channel gate, and a gain parameter $\alpha$:

$$
u_t = \mathrm{ReLU}(W_u x_t + b_u), \qquad
z_t = W_o\big((1 + \alpha p_t) \odot u_t\big) + b_o ,
\tag{8}

$$

with the slow state and gate of Eq. (3): a leaky integrator of the trial-level reward and a per-channel hysteresis. We report per-block accuracy, i.e. the mean accuracy over the 40 batches that separate two rule switches, because that is the timescale on which the gate is supposed to act.

## 4.2 The observation

![Figure 2](out/fig2_cycle3.png)

**Figure 2.** The leaky gate cannot hold a decision. Top: per-batch accuracy on the binary rule-switching task, with vertical lines marking rule switches; the trace alternates between blocks at ceiling and blocks in which the gate chatters. Bottom: gate state $p$ and slow state $s$. Full specification; mean of three seeds, shading in the top panel is the standard deviation. Figure 2 shows the result. The per-block accuracy does not settle; it alternates between $\approx 1.0$ and $\approx 0.5$. The overall accuracy is $0.763$ over three seeds, compared with $0.469$–$0.485$ for the same network without a gate and $0.850$ for the latched unit of Section 6 (ten seeds). The oscillation is not noise: it is present in every seed, and the block means differ by less than $0.01$ across seeds at each phase. Two details of the data are worth recording. The period is exactly two blocks. The gate is not merely noisy; it is *phase-locked* to the rule schedule with a lag of one block. In the locked blocks the gate happens to be in the state the current rule requires, and accuracy is at ceiling; in the alternating blocks it is in the state the *previous* rule required, and accuracy is at the level of a systematically wrong classifier. The lower panel of Figure 2 shows the mechanism directly: the slow state $s$ is driven up during the correct blocks and down during the incorrect ones, and $p$ follows it with a delay. The naive recovery metric is meaningless here. If one measures "trials to regain 90% accuracy after a switch", the oscillating unit scores 6.3 — better than the no-gate baseline's 35. That number is an artefact: a block that happens to be in phase reaches 90% within a few trials, and the metric averages over both phases. Any evaluation of a stateful gate must therefore report per-block accuracy, or first verify that the state is being held. We used the latter as a health check throughout.

## 4.3 Why the leaky state has no attracting state

The mechanism is visible in Eq. (3). The slow state is a first-order filter driven by the reward:

$$
s_t = (1-\lambda) s_{t-1} + \lambda\,\sigma(w_s r_t),
\qquad s^\ast = \sigma(w_s r_t).
\tag{9}

$$

Because $\sigma(\cdot) \in (0,1)$ and $w_s > 0$, a correct trial drives $s_t$ towards $\sigma(w_s) \approx 0.88$ and an incorrect trial drives it towards $\sigma(-w_s) \approx 0.12$. The gate is a threshold on $s_t$: it opens when $s_t$ crosses $\theta_{\mathrm{on}}$ and closes when $s_t$ falls below $\theta_{\mathrm{off}}$. Now consider the closed loop. The gate opens because the model is wrong. Opening the gate inverts the gain, which (on this task) makes the model right. Being right drives $s_t$ back towards $0.88$, which eventually closes the gate again, which makes the model wrong again. Every action the gate takes removes the evidence that justified it. There is no state in which the gate is both open and supported by the signal that opened it, because the signal is defined by the error the gate was introduced to remove. This is the precise sense in which the leaky unit fails. It is not that the dynamics are unstable in the numerical sense — they are bounded and reproducible. It is that the leaky formulation makes the gate's own success into its reset signal.

## 4.4 Why the period is two blocks, not something else

If the gate merely reset itself, one would expect a fast oscillation with a period set by $\tau_s$. What we observe instead is a slow one, phase-locked to the task. The reason is that the gate's correction arrives one block late, and a one-block lag is self-sustaining. Suppose the gate is in the wrong state at the start of a block. The model is then systematically wrong for that block, the slow state (here a leaky integrator) accumulates evidence, and the gate flips. But by the time the flip has occurred and the fast pathway has re-equilibrated, the rule has flipped again. The gate is now correct for the *previous* rule, which is the wrong state for the current one. The same sequence repeats, always one block behind. This is the standard signature of delayed feedback [37]: the loop locks to the driving frequency with a fixed phase lag, and the lag is stable because each correction is triggered by the preceding block's errors. The lag is set by how long the leaky integrator takes to cross its threshold, of order $\tau_s \ln$ of the distance to the fixed point. That is why the oscillation is only clean when $\tau_s$ is small compared with $B$: at $\tau_s = 2$ and $5$ the pattern becomes irregular, and at $\tau_s = 20$ the gate is too slow to track at all.

## 4.5 Ruling out the alternatives

Three explanations other than the leaky dynamics are available, and we tested each. Is the base task simply too hard? No. The same network, trained on the same data with a *static* rule (no switches), reaches $0.992$ within one epoch. The representational capacity is sufficient; what fails is the switching. Is the oscillation an optimization artefact? No. It is present in every seed we ran, on both synthetic prototypes and handwritten digits, and with both per-block and per-trial reward granularity. It therefore belongs to the closed loop rather than to a particular run or initialization. Is it specific to our simplified implementation? No — it is worse under the full specification. With learnable per-channel thresholds, a learnable $w_s$, and per-trial rewards, the same task yields $0.492$–$0.519$ (per-block rewards) or a sharper $0.50/1.00$ alternation (per-trial rewards), as reported in Section 6.7. Making the gate more expressive makes the oscillation more regular, not less.

## 4.6 Summary of the section -

A leaky slow state driven by a symmetric reward has no attracting state: success resets the gate.
- The resulting dynamics are a phase-locked period-2 oscillation, with a one-block lag relative to the rule schedule.
- The failure is specific to the dynamics, not to capacity, optimization, or our implementation; it is amplified by a more expressive gate.
- A stateful gate must therefore be evaluated on per-block accuracy, and any recovery-time metric must first verify that the state is actually held. The next section isolates the second failure mode, which is independent of this one: even a gate that holds its state can destroy training if it moves faster than the learner.

---

# 5. Failure II: a gate that is faster than the learner

Section 4 described a gate that cannot hold its state. This section describes a second, independent failure: a gate that holds its state perfectly and still destroys the network, because it changes on the same timescale as the weights that must learn from it. The two failures are logically independent. A gate can hold its state and be fast (a latch fired on every batch); it can be slow and fail to hold (a leaky integrator with a long $\tau_s$, which drifts continuously); or it can do both wrong at once, which is the leaky unit of Section 4. The fix of Section 6 addresses both, and it is worth being clear that it addresses two different things.

## 5.1 The manipulation

We need a gate whose state changes, but whose changes carry no information — a "null gate" that isolates the effect of change itself from the effect of a useful change. We therefore keep the network, the data, and the optimizer fixed, and resample the gate mask every $T$ batches:

$$
p^{(k)}_i \sim \mathrm{Bernoulli}(0.5), \qquad k = \lfloor t/T \rfloor .
\tag{10}

$$

Each mask is a random half-inversion of the hidden layer. Because of Section 7.2, a *fixed* mask is absorbed by the readout and has no effect; the only variable is how often the mask changes. The task is ten-class MNIST (20,000 training images, two epochs, three seeds); the gate is applied with $\alpha=-2$ and is not learned.

## 5.2 The phase curve

![Figure 3](out/phase_full.png)

**Figure 3.** (a) Steady-state accuracy against the gate update period $T$ on ten-class MNIST; the dashed line is a fixed mask. (b) Accuracy as a function of the batches elapsed since a gate change, for $T=80$ and $T=160$; the recovery time $\tau_{\mathrm{adapt}}$ is 30–40 batches. Figure 3(a) shows steady-state accuracy as a function of $T$ on a logarithmic axis.

**Table 2.** Steady-state accuracy on ten-class MNIST as a function of the gate update period $T$ (mean of three seeds). A fixed mask is the $T=\infty$ case.
| $T$ (batches) | 1 | 2 | 5 | 10 | 20 | 40 | 80 | 160 | fixed |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy | .37 | .22 | .22 | .18 | .21 | .32 | .56 | .79 | **.93** |
Three regimes are visible. - **$T \le 20$: collapse.** Accuracy sits at $0.18$–$0.22$, well below the $0.93$ obtained with a fixed mask and at or below the $0.10$ prior. The network does not learn a degraded solution; it fails to learn.
- $40 \le T \le 160$: recovery, incomplete. Accuracy climbs monotonically but has not reached the fixed-mask level even at $T = 160$, where it is $0.79$ against $0.93$.
- **$T = \infty$: absorption.** The gate has no effect at all, as established in Section 7.2.

## 5.3 Why: the readout cannot track a moving target

The mechanism is that the gate changes the function that the readout has to fit. If we denote by $f_T$ the function computed with mask $p^{(k)}$, the readout is being asked to minimize

$$
\sum_k \sum_{t \in [kT,(k+1)T)} \mathcal{L}\big(f_T(x_t;\theta), y_t\big)
\tag{11}

$$

with a single set of weights $\theta$. When $T$ is small compared with the time the optimizer needs to re-fit, the sum in (11) has no common minimum: successive terms pull the readout in incompatible directions, and the result is a compromise that fits none of them. This is the same obstruction as learning under a non-stationary label distribution, but generated internally by the gate rather than by the data. To quantify the timescale, we measured the recovery profile directly. Figure 3(b) plots accuracy as a function of the number of batches elapsed since a mask change, averaged over all changes in an epoch, for $T = 80$ and $T = 160$.

**Table 3.** Recovery of accuracy after a gate change, averaged over all changes in an epoch (one seed, 20,000 training images).
| Batches since change | 0–9 | 10–19 | 20–29 | 30–39 | 40–49 |
|---|---|---|---|---|---|
| $T=160$ | .11 | .30 | .56 | .79 | .86 |
| $T=80$ | .08 | .13 | .36 | .66 | .76 |

Accuracy starts at the level of a random classifier ($\approx 0.1$), and takes roughly **30–40 batches** to approach its steady state. We denote this recovery time $\tau_{\mathrm{adapt}}$. The phase curve is then read directly: the transition from collapse to partial recovery occurs where $T$ becomes comparable to $\tau_{\mathrm{adapt}}$.

At $T = 20 \approx \tau_{\mathrm{adapt}}/2$ the gate changes before the readout has recovered; at $T = 160 \approx 5\,\tau_{\mathrm{adapt}}$ there is time to re-fit, and accuracy is high — though still short of the fixed-mask baseline, because every change destroys part of what the previous interval built.

## 5.4 The criterion, and its practical form

The results above condense into a single requirement: > **(C2)** The gate's update period must be much larger than the readout's adaptation time, $T \gg \tau_{\mathrm{adapt}}$. Two remarks on how to use (C2). First, it is a *ratio*, not a constant. In our experiments $\tau_{\mathrm{adapt}}$ was 30–40 batches, but it is a property of the learner (learning rate, architecture, batch size), not of the task. A designer should measure it once (by perturbing the gate and watching the accuracy recover) and then set the update period from it. The measurement costs one short run and converts (C2) from a slogan into a number. Second, even a generous $T$ leaves a residual cost. The fixed-mask ceiling of $0.93$ was not reached at $T = 160$; it was approached. A gate that changes $m$ times during training pays roughly $m \cdot \tau_{\mathrm{adapt}}$ batches of degraded accuracy. This is the quantitative form of the old advice that memory should be updated rarely: the cost of an update is not the update itself but the re-learning that follows it.

## 5.5 The anomaly at $T=1$

The leftmost point of Figure 3(a) does not follow the trend: at $T = 1$ accuracy rises to $0.37$ with a large variance ($\mathrm{sd} = 0.16$). The explanation is that $T=1$ is not the limit of fast switching but a different regime. When the mask is redrawn every batch, the network faces a *distribution* of masks rather than a sequence of them, and the expected function is mask-averaged. A linear readout can then learn a solution that is insensitive to the mask — in effect, it learns the average of the two diagonal matrices, which is close to a scaled identity. The resulting solution is better than the compromised solutions in the collapsed regime, but it is not a solution to the task as posed, and its instability (the variance is an order of magnitude larger than at other points) makes it useless in practice. We mention the point because it is easy to mistake for noise, and because it illustrates a general caution: the "fastest" gate is not the worst case in every metric.

## 5.6 Relation to Failure I

The two failures have different signatures, different causes, and different fixes.

**Table 4.** The two failure modes compared.
| | Failure I (Section 4) | Failure II (Section 5) |
|---|---|---|
| Symptom | period-2 oscillation, block-level | collapse, no learning |
| Cause | leaky state resets on recovery | non-stationary function |
| Remedy | counter latch (Section 6.2) | rare updates (Section 6.2) and warm-up (Section 6.3) |
| Diagnostic | per-block accuracy | phase curve vs $T$ |

A unit that fixes one and not the other still fails: the latched gate of Section 6 would collapse if it fired every batch, and the slow gate of this section would oscillate if it were leaky. The next section introduces a single change that satisfies both (an integrate-and-fire counter with an explicit refractory period) together with a warm-up phase that makes the first update informative.

## 5.7 Summary of the section -

A gate that changes on the timescale of learning makes the target non-stationary and prevents training: accuracy falls to $0.18$–$0.22$.
- The relevant timescale is the readout's adaptation time, measured here at 30–40 batches; the transition occurs when the gate's update period approaches it.
- Even a gate that changes rarely pays a residual cost, because each change forces re-learning.
- The anomaly at $T=1$ is a change of regime, not noise.

---

# 6. A latch that holds: from leaky integration to integrate-and-fire

Sections 4 and 5 showed that the natural formulation of the HSG fails in two distinct ways: a leaky slow state resets itself once performance recovers, and a gate that updates on the timescale of learning destabilizes the readout. Both failures share a single cause — the gate has no mechanism that makes its state *persist* across the interval in which it is needed. In this section we replace leaky integration with an integrate-and-fire counter, optionally precede it with a short warm-up, and show that the resulting unit holds its state and obeys an exact design equation.

## 6.1 Why leaky integration cannot hold

Let $s_t \in [0,1]^n$ be the slow state and $p_t \in \{0,1\}^n$ the gate, with

$$
s_t = (1-\lambda)\, s_{t-1} + \lambda\, \sigma\!\left(w_s \cdot r_t\right),
\qquad \lambda = 1/\tau_s ,
\tag{12}

$$

where $r_t \in \{-1,+1\}$ is the trial-level reward and $\sigma$ is the logistic function. The gate is a per-channel hysteresis on $s_t$ with thresholds $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$. Equation (12) has a fixed point at $s^\ast = \sigma(w_s r_t)$. Because $r_t$ is positive whenever the model is correct, $s_t$ is driven *back* towards $s^\ast$ as soon as the error that opened the gate disappears. With a symmetric reward the gate therefore has no attracting state: it opens on errors and closes on recovery, and the closed loop settles into a period-2 orbit in which the gate is correct on one block and wrong on the next. Figure 2 shows the orbit for the full specification (learnable per-channel thresholds, learnable $w_s$, per-trial rewards); the per-block mean accuracy alternates between $\approx 1.0$ and $\approx 0.5$, and within the failing blocks the gate flips several times per block. The point is not that the dynamics are noisy — they are deterministic and reproducible across seeds. The point is that the leaky state contains no memory of the decision it just made. Once performance recovers, the evidence that justified the previous decision has decayed away.

## 6.2 The latch

We replace (12) with an integrate-and-fire counter. Let $e_t = 1$ for a failed trial and $0$ otherwise, and $c_t$ a non-negative counter,

$$
c_t = \max\!\left(0,\; c_{t-1} + 2e_t - 1\right),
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

Three properties distinguish (13)–(14) from (12). (i) The state is an accumulator, not a filter. Errors add; they are not weighted against a decaying trace. A single recovered block does not cancel a decision. (ii) The transition is discrete and rare. The gate changes only when $K$ errors have accumulated. Between transitions $p_t$ is constant, so the function computed by the network is piecewise stationary — the condition identified in Section 5 as necessary for stable learning. (iii) The reset is explicit. After a flip the counter returns to zero, so the next transition requires a fresh burst of $K$ errors. This is a refractory period: the gate cannot chatter. The latch is the discrete analogue of the plateau potential that motivated the unit in Section 1 — a thresholded, self-holding state that is released by an explicit signal rather than by decay. Unlike the leaky formulation, it does not claim to reproduce the subthreshold dynamics of a dendrite; it reproduces the *decision* those dynamics implement.

## 6.3 Warming up the readout

Table 5 reports the ablation of the two ingredients. The latch works without a warm-up (0.831) and improves modestly with one (0.859, a gain of 0.03 over three seeds); the leaky gate fails in both cases (0.477 and 0.491). A two-phase schedule is therefore adopted as a default, not a requirement: - **Phase 1 (warm-up).** Train with $p \equiv 0$ and no rule switches, so that the readout learns the base mapping while the gate is inert.
- **Phase 2 (adaptation).** Enable rule switches and the latch.

**Table 5.** Ablation of the two ingredients of the fix (binary rule switching, $B=40$, $K=B/8$, three seeds).
| Gate | Warm-up | Accuracy |
|---|---|---|
| Leaky | no | 0.477 |
| Leaky | yes | 0.491 |
| Latch | no | 0.831 |
| Latch | yes | 0.859 |

Two things are worth noting. First, the warm-up is not what makes the latch work: the counter can accumulate from a random initialization and still converge, because its flip is restorative rather than random. Second, the warm-up does nothing for the leaky gate, which is consistent with the analysis of Section 4: the leaky state fails not because it starts in the wrong place but because it cannot hold.

We kept the warm-up because it costs one epoch and removes a source of variance when the counter threshold is small, but the results do not depend on it.

## 6.4 A design equation

Under the following assumption the behavior of the latched unit is exactly predictable. > **(A1)** The logits required by the two rules are negatives of one another up to an additive constant, $z^{(B)} = -z^{(A)} + c$, and the gate is a global gain inversion with $\alpha = -2$. By Lemma 1 (Section 7.1) this makes the rule change a genuine involution of the predicted labels, which is possible exactly when the task is binary. Under (A1), every trial in a block following a switch is misclassified until the gate flips. Hence $e_t = 1$ for all $t$ in the block, the counter increases by one per trial, and the flip occurs at trial $K$. The inversion then restores the correct mapping exactly, so the remaining $B-K$ trials are correct. > **Proposition 1.** Under (A1), the recovery time after a rule switch and the block accuracy of the latched unit are
>

$$
T_{\mathrm{rec}} = K, \qquad \mathrm{Acc} = 1 - \frac{K}{B}, \tag{15}

$$

> where $B$ is the block length in trials. Equation (15) is a *design* equation rather than a discovery: the recovery time is, by construction, the number of errors the counter must accumulate. What is not definitional is that this latency is the only cost.

The oracle comparison in Section 6.8 shows that once the gate fires, the unit behaves as though the change had been announced, so $K$ is a *detection* budget and not an approximation to one. Its content lies in the assumption. (A1) is not automatically satisfied: it fails whenever the new rule is not a sign inversion, and (as Lemma 1 makes precise) a sign inversion is a genuine rule change only for binary tasks. The leaky unit of Section 6.1 satisfies none of it. What (15) buys is a predictable trade-off: the designer chooses a recovery budget $K$ and reads off the steady-state accuracy.

## 6.5 Verification

We swept $K \in \{2,3,5,8,10,16,20\}$ with $B = 40$ over five seeds, using the binary rule-switching task of Section 4 (handwritten digits, classes 3 vs 8, rules inverted every 40 batches).

![Figure 4](out/k_law5.png)

**Figure 4.** The design equation. Left: recovery time against $K$ (dashed: $y=K$). Right: block accuracy against $K$ (dashed: $1-K/B$). Five seeds; error bars are standard deviations; $B=40$. Table 6 reports the raw data; Figure 4 plots it against Eq. (15).

**Table 6.** Verification of the design equation over five seeds, $B=40$.
| $K$ | $T_{\mathrm{rec}}$ (measured) | $K$ (predicted) | Acc (measured) | $1-K/B$ |
|---|---|---|---|---|
| 2 | 2.0 | 2 | 0.948 | 0.950 |
| 3 | 3.0 | 3 | 0.923 | 0.925 |
| 5 | 5.0 | 5 | 0.874 | 0.875 |
| 8 | 8.0 | 8 | 0.801 | 0.800 |
| 10 | 10.0 | 10 | 0.752 | 0.750 |
| 16 | 16.0 | 16 | 0.601 | 0.600 |
| 20 | 20.3–22.2 | 20 | 0.538–0.562 | 0.500 |

For $K \le 16$ the measured recovery time equals $K$ exactly and the measured accuracy matches $1-K/B$ to within $0.003$; the standard deviation across seeds is below $0.01$ at every $K$. *Implementation note.* The sweep in Table 6 uses a counter in which a trial counts as failed when its accuracy falls below 0.9, whereas the remaining experiments use the example-level form of Eq. (5). The two differ only in how a partially correct trial is counted; where both were run (Section 6.7) they agree to within 0.01.

The equation is not fitted — the dashed lines in Figure 4 are (15) with no free parameters. The sweep uses the augmented digits task, in which the readout is saturated and assumption (A1) holds. Repeating it on real MNIST, where the readout is not, gives $T_{\mathrm{rec}} \approx K + 1.5$–$3$ ($6.5$ at $K=5$, $13.2$ at $K=10$, unchanged when the estimator uses a three-batch window instead of a single batch): when some post-switch trials are still correct by chance, the counter nets fewer than one error per trial, and recovery takes longer than $K$.

The direction and the size of the deviation are what (A1) predicts, which we regard as support for the accounting rather than a failure of it.

### 6.5.1 The law scales with the block length

Equation (15) predicts not only the $K$-dependence at fixed $B$ but the $B$-dependence at fixed ratio $K/B$. We repeated the sweep at $B=20$ and $B=80$ with $K=B/8$ and $K=B/4$ (two seeds).

**Table 7.** The law across block lengths. The prediction depends only on the ratio $K/B$.
| $B$ | $K$ | $K/B$ | Accuracy (measured) | $1-K/B$ |
|---|---|---|---|---|
| 20 | 2 | 0.125 | 0.887 | 0.900 |
| 20 | 5 | 0.250 | 0.720 | 0.750 |
| 40 | 5 | 0.125 | 0.858 | 0.875 |
| 40 | 10 | 0.250 | 0.728 | 0.750 |
| 80 | 10 | 0.125 | 0.867 | 0.875 |
| 80 | 20 | 0.250 | 0.741 | 0.750 |

![Figure 5](out/fig7_traces.png)

**Figure 5.** Accuracy as a function of the trial index within a block, for $K=5$ and $K=20$ ($B=40$, two seeds). The $K=5$ unit is correct from trial 5 onwards; the $K=20$ unit has not finished recovering when the block ends, which is the breakdown discussed in Section 6.7. Accuracy depends on the ratio, not on the absolute block length: at $K/B = 0.125$ the measured values are 0.858–0.887 for $B = 20$–$80$, and at $K/B = 0.25$ they are 0.720–0.741 across all three. The measured values sit 0.01–0.03 below the prediction, the same residual seen in Table 6, which we attribute to the readout not being perfectly saturated in the trials immediately after a flip.

### 6.5.2 Four datasets

To check that the effect is not a property of one dataset, we repeated the experiment on four binary tasks from three modalities: two class pairs from handwritten digits (3 vs 8, and 0 vs 1), a tabular medical dataset (breast cancer, 30 features) and a chemical one (wine, 13 features). The tabular sets were standardized and augmented with Gaussian noise to 60,000 examples. Table 8 reports the result together with two further controls. The latched unit improves on the no-gate baseline by 0.40–0.43 in every case, from $0.424 \to 0.877$ on the easiest task to $0.448 \to 0.849$ on the hardest, so neither the direction nor the size of the effect is specific to one dataset. We also checked whether the result depends on the augmentation used to reach 60,000 examples. Repeating the task on the *un-augmented* subsets of MNIST (9,943 real images for 3 vs 8 and 10,610 for 0 vs 1) gives $0.572 \to 0.867$ and $0.599 \to 0.872$ (panel E of Table 8). The effect is therefore a property of the task and the unit, not of the augmented data.

### 6.5.3 Robustness and an oracle decomposition

Across hidden widths of 32 to 128 and learning rates from $3\times10^{-4}$ to $3\times10^{-3}$, accuracy stays within 0.846–0.866 (nine configurations, two seeds each). We extended the width up to 8,192 units. On this task the latched unit stays between 0.856 and 0.867 for widths from 32 to 1,024, and declines slowly beyond that ($0.853$, $0.831$, $0.838$ at 2,048, 4,096 and 8,192), while the no-gate baseline rises steadily with capacity ($0.555$ at 64 to $0.756$ at 8,192). Two things follow. Up to a thousand units the latched accuracy is pinned by $1-K/B$ rather than by capacity, as Eq. (15) predicts. Beyond that the pinning weakens, because a wide network begins to track the switch on its own, and the margin narrows monotonically from 0.30 at 64 units to 0.11 at 4,096 and 0.08 at 8,192 — a factor of about 0.75 per doubling of width. The gate is therefore best understood as a substitute for capacity: it buys the most where the backbone is smallest. We cannot fully separate capacity from training stability here (the wider networks may drift less for optimisation reasons rather than representational ones) so this reading is a hypothesis that the trend supports, not a mechanism we have isolated. Per-width and per-seed values are in Supplementary Table S1. We also ran an oracle whose gate is set from the true rule rather than from the counter, so that it is never in the wrong state. The oracle reaches 0.996, against 0.859 for the counter, and the difference is $0.14 \approx K/B = 0.125$. This decomposes the loss: once the gate is in the correct state the unit is essentially perfect, and the whole of its cost is the $K$ trials spent detecting the switch — which is exactly what Proposition 1 accounts for.

**Table 8.** Additional controls. (A) Four binary datasets. (B) Robustness to width and learning rate (digits). (C) Oracle decomposition on digits. (D) Alternative backbones. (E) Real images without synthetic augmentation. Width scaling is reported in Supplementary Table S1.
| Panel | Configuration | Accuracy |
|---|---|---|
| A | digits 3v8, no gate / latch | 0.463 / 0.877 |
| A | digits 0v1, no gate / latch | 0.424 / 0.877 |
| A | breast cancer, no gate / latch | 0.448 / 0.849 |
| A | wine, no gate / latch | 0.435 / 0.866 |
| B | width 32 / 64 / 128, lr $3\times10^{-4}$–$3\times10^{-3}$ (9 configs) | 0.846–0.866 |
| C | digits 3v8, latch / oracle | 0.859 / 0.996 |
| D | CNN backbone, no gate / latch | 0.509 / 0.871 |
| D | attention backbone, no gate / latch | 0.526 / 0.846 |
| E | MNIST 3v8, un-augmented, no gate / latch | 0.572 / 0.867 |
| E | MNIST 0v1, un-augmented, no gate / latch | 0.599 / 0.872 |

### 6.5.4 Robustness to noise and to non-periodic switching

Three further checks address conditions under which the counter might be expected to fail. **Counter design.** Table 9 compares three ways of maintaining the counter at zero noise: subtracting the correct trials whenever a batch is clean (the variant used elsewhere in the paper), never subtracting, and exponential decay. The simplest variant (never subtracting) is marginally the best (0.874 against 0.861), and decay is clearly worse (0.825). The subtraction was introduced to prevent isolated errors from accumulating during long correct stretches, and it does no harm, but it is not load-bearing. **Noisy feedback.** Real supervision is noisy: some errors are missed and some successes are reported as failures. We corrupted the error count with zero-mean binomial noise of strength $\varepsilon$ and swept $\varepsilon \in \{0, 0.05, 0.1, 0.2, 0.3\}$. The latch is essentially unaffected (accuracy moves from 0.861 to 0.855 across the whole range) while the leaky gate degrades monotonically from 0.698 to 0.517 (Figure 6). This is the clearest single argument for integration over leaky filtering: a counter is insensitive to the *variance* of the error signal, whereas a leaky state's fixed point moves with its mean. **Non-periodic switching.** All experiments so far switch the rule at fixed intervals, and a reviewer may reasonably ask whether the mechanism depends on that regularity. We repeated the binary task with block lengths drawn uniformly from 20 to 60 batches. The latched unit reaches 0.868 against 0.546 for the network without a gate, so the mechanism does not require a known period — it only requires that the switches be rarer than its own update timescale. **Long horizon.** Finally, we ran the adaptation phase for ten epochs, i.e. about 234 rule switches. Per-epoch accuracy moves between 0.843 and 0.850, with a first-to-last drift of $-0.007$: the gate does not accumulate error, drift, or slowly lose the representation over a long sequence of decisions.

**Table 9.** Robustness checks. (A) Counter variants, $\varepsilon=0$. (B) Non-periodic switching, block length $U\{20,\ldots,60\}$. (C) Long-horizon stability, two seeds.
| Panel | Configuration | Accuracy |
|---|---|---|
| A | counter with subtraction (used in this paper) | 0.861 |
| A | counter without subtraction | 0.874 |
| A | counter with exponential decay | 0.825 |
| B | latch, random block lengths | 0.868 |
| B | no gate, random block lengths | 0.546 |
| C | long horizon, 10 epochs (234 switches) | 0.843–0.850 |

![Figure 6](out/fig9_noise.png)

**Figure 6.** Accuracy against reward noise for the latched and leaky gates (three seeds). The latch is flat; the leaky gate degrades monotonically.

### 6.5.5 Backbone generalization

Every experiment so far uses a single hidden layer. We repeated the binary task with two other backbones: a small convolutional network (two convolution–pool blocks feeding a 64-unit layer) and a single self-attention block over eight feature tokens ($d=32$, four heads, mean-pooled). Both feed the same gated layer, and both are trained with the same protocol. Panel D of Table 8 reports the result: $0.509 \to 0.871$ for the convolutional backbone and $0.526 \to 0.846$ for the attention backbone, against chance without the gate. The mechanism is therefore not specific to the multilayer perceptron used in the rest of the paper.

## 6.6 Where the equation stops working

At $K = 20 = B/2$ the law breaks: recovery rises to $20.3$–$22.2$ and accuracy falls below the prediction. The reason is structural. The counter needs $K$ trials to accumulate, and the block must still contain enough correct trials for the flip to be *observed* as an improvement. When $K$ approaches $B/2$ the two requirements collide, and beyond $K = B/2$ the gate cannot complete a decision within a block at all. We therefore state the validity condition of the design equation explicitly:

$$
K < B/2. \tag{16}

$$

Equation (16) is not an empirical fit either; it follows from the same accounting as Proposition 1, and it is the practical constraint a designer faces when choosing a recovery budget.

## 6.7 Robustness to the full specification

The results above were obtained with the full specification of the unit: learnable per-channel thresholds $\theta_{\mathrm{on}}, \theta_{\mathrm{off}}$ with a soft ordering constraint, a learnable slow weight $w_s$, and per-trial rewards. Table 10 compares four variants.

**Table 10.** Robustness to the full specification (three seeds).
| Gate | Reward granularity | Accuracy |
|---|---|---|
| Leaky | per block | 0.492–0.519 |
| Leaky | per trial | 0.763 |
| Latch | per block | 0.856–0.862 |
| Latch | per trial | 0.856–0.862 |

Two observations are worth recording. First, the latch is insensitive to reward granularity (both variants give $0.86$ with stable per-block accuracy) whereas the leaky gate degrades further under the full specification ($0.49$ versus $0.68$ in the simplified version). Learnable per-channel thresholds make the leaky gate change *faster*, which moves it further into the unstable regime of Section 5; the failure is therefore not an artefact of our simplification but is amplified by the full specification.

Second, the small difference between the $0.86$ here and the $0.875$ predicted by (15) at $K=B/8$ comes from the sample-level counter, which fires a fraction of a block later than the block-level counter assumed in Proposition 1.

## 6.8 Comparison with gated baselines

Figure 7 shows the loss during adaptation for the three conditions. Only the latched unit goes below the chance level; a gate that is present but not held leaves the loss at $\ln 2$.

![Figure 7](out/fig4_loss.png)

**Figure 7.** Training loss during the adaptation phase for a plain MLP, the leaky gate and the latched gate. Only the latched gate passes below the chance level of $\ln 2$; the other two stall at it. Figure 8 places the latched unit beside three controls on the binary rule-switching task, under identical protocols and budget.

![Figure 8](out/fig_baselines.png)

**Figure 8.** Main comparison on the binary rule-switching task (ten seeds; error bars are 95% confidence intervals). All models use the default readout learning rate; a tuned ungated network reaches 0.785 and an oracle that knows where the boundaries fall reaches 0.921 (Section 6.8), so the margin shown here overstates what tuning cannot recover. Parameter counts, including the readout: MLP 4,290; GLU 8,450; LSTM controller 5,587; latched unit 4,291. Ten seeds were run for each model. The latched unit reaches 0.850 (95% CI 0.001) against 0.473 (0.005), 0.472 (0.005) and 0.512 (0.001) for the MLP, GLU and LSTM respectively; the paired differences are +0.377, +0.378 and +0.337, and they are positive for every seed (minimum +0.335), so the ordering does not depend on a favourable draw. An exact paired sign-flip test gives $p = 0.002$ for each of the three comparisons, the smallest value attainable with ten seeds; Holm correction across the three leaves $p \leq 0.006$. The GLU cannot track the rule, because its gate is a function of the current input and carries no state. The LSTM controller has state but does not learn to use it: twelve configurations (learning rate, hidden size, truncation window) all landed between 0.510 and 0.513, and a substantially larger controller (64 hidden units, a four-value accuracy history, window 20, five epochs, learning rate $3\times10^{-3}$) reaches only 0.526, and a gate that flips a binary state on a noisy reward is evidently hard to discover by gradient descent, while the counter implements it directly. Giving the controller a *binary* output with a straight-through estimator (the same action as ours) does not help: it reaches 0.513, indistinguishable from the continuous version. We regard this as a robust negative result for the learned controller rather than as under-training (Section 8.3).

Two further controls sharpen the comparison, and both reduce the margin. (We note that the period-2 oscillation of Section 4 is characterised empirically, not analytically: we do not derive its period from the loop equations, and the phase diagram of Section 5 is likewise a measurement rather than a prediction.) The ungated baseline is sensitive to the learning rate of the readout. Raising it tenfold, from $10^{-3}$ to $10^{-2}$, takes the ungated network from 0.542 to 0.727; a hundredfold, to $10^{-1}$, reaches 0.785 (three seeds). The advantage of the latch over a *tuned* ungated network is therefore about 0.08, not the 0.32 obtained against the default rate.

The default rate is the one used for every model in Figure 8, so the comparison there is fair as a protocol, but it overstates what tuning alone cannot recover. Detection and action can be separated. Using the same counter to trigger a *reset of the readout* rather than a sign flip gives 0.838 against 0.864 for the flip: the particular action matters little. Giving the reset an oracle that knows where the boundaries fall gives 0.921.

The picture is that detection is the expensive part and the action is cheap — a self-contained detector recovers about 93% of what an oracle achieves, without being told when the rule changes. This is also the non-trivial content of the design equation: Eq. (15) says what the detection costs in latency, and the oracle comparison says that this latency is the *only* cost.

## 6.9 Adaptation without labels

Everything above assumes that the rule change can be detected from errors, and that a gradient step is available to act on that detection. In a deployed system neither is guaranteed: labels are often unavailable, and what arrives instead is a scalar outcome, such as the fraction of the last batch that a downstream check accepted. This setting distinguishes the gate from gradient adaptation structurally rather than by a margin, so we tested it explicitly.

The protocol is the same binary task, trained normally with labels, after which the feature layer is frozen and the rule begins to flip every $B$ batches. From then on the model receives only the batch-level scalar; no per-example label is ever shown. Four conditions are compared: frozen (no adaptation), a policy-gradient update of the readout (REINFORCE, using the scalar as reward), the latched gate, and an oracle that is told when the rule flips. Three seeds, two adaptation epochs.

Frozen and policy-gradient adaptation are indistinguishable: $0.520$ and $0.527$. The latch reaches $0.878$, and the oracle $0.964$. The per-block pattern explains why. Without adaptation the accuracy alternates between about $0.99$ and $0.02$ as the rule flips; the policy-gradient update moves it not at all, because a single scalar per 64 examples carries too little information to estimate a gradient for a 128-dimensional readout, and the score-function estimator is swamped by its own variance. The gate needs one bit — whether the block was right or wrong — and it consumes that bit once per $K$ trials.

This is the clearest statement of what the mechanism buys. It is not a cheaper approximation to gradient adaptation; it is the only one of the two that operates when the feedback is one number per batch. The qualification is that we did not tune the policy-gradient baseline exhaustively — a variance-reduced estimator, a learned baseline, or a longer horizon would narrow the gap — but the gap here is $0.35$, and the two computations differ in kind, not only in degree.

## 6.10 Summary of the section -

A leaky slow state cannot hold a decision: it resets when performance recovers, giving a reproducible period-2 orbit.
- Replacing leaky integration with an integrate-and-fire counter (optionally preceded by a short warm-up) yields a gate that holds.
- Under the involution assumption the unit obeys an exact design equation, $T_{\mathrm{rec}} = K$ and $\mathrm{Acc} = 1-K/B$, valid for $K < B/2$.
- The equation is a design rule, not a discovery: its content is the assumption, and Section 7 shows what happens when the assumption fails.

---

# 7. When the gate can work at all: realizability, absorption, and the ten-class control

Section 6 established that the latched unit can hold a decision and that its recovery time is a design parameter. Both statements were conditional on an assumption (that the rule change is a sign inversion) and we deliberately deferred its justification. This section supplies it. We show that the gate's action is a label involution only for binary tasks (Lemma 1), that a gate which does not change is absorbed by the readout and therefore cannot matter, and that a gate which changes too often destroys the representation. Together these give a three-item checklist for deciding whether a gain-inversion gate is the right component for a problem.

## 7.1 Realizability

The gate acts on the hidden layer by elementwise multiplication, $h \mapsto (1+\alpha p)\odot h$, and the readout is linear, $z = W_o h + b_o$. With $\alpha = -2$ and $p \in \{0,1\}^n$ the action on the logits is

$$
z \;\mapsto\; -z + b_o' .
\tag{17}

$$

Because the softmax is shift-invariant, the additive term does not affect the decision, and we may study the map $T: z \mapsto -z$ on the logits. > **Lemma 1.** *The map $T(z) = -z$ induces a permutation of the predicted labels if and only if the number of classes is $K = 2$. For $K \ge 3$ no permutation $\pi$ satisfies $\arg\max(-z) = \pi(\arg\max z)$ for all $z$.* *Proof.* For $K=2$ the predicted label is $\mathbb{1}[z_1 > z_0]$, and $\arg\max(-z) = 1 - \arg\max(z)$: negation swaps the two labels, which is an involution. For $K \ge 3$, negation maps the region where class $k$ is most likely onto the region where $k$ is *least* likely, i.e. $\arg\max(-z) = \arg\min(z)$. Fix $k_1 \ne k_2$. Choose $z$ with $\arg\max z = k_1$ and $\arg\min z = k_2$; then $T$ maps a prediction of $k_1$ to $k_2$. Choose $z'$ with the same $\arg\max z' = k_1$ but $\arg\min z' = k_3 \ne k_2$; then $T$ maps the same prediction $k_1$ to $k_3$. A permutation would have to map $k_1$ to both $k_2$ and $k_3$, which is impossible. $\square$ Lemma 1 is the precise form of the intuition that a gain-inversion gate can "flip" a binary decision and nothing more. It also disposes of a natural but incorrect hope: that a per-channel gate could implement a richer label permutation. A per-channel gain produces a *diagonal* linear map on the hidden layer, which the linear readout can undo (see Section 7.2); the only non-redundant action it has is the global sign inversion, and that action is exhausted by Lemma 1. Two consequences follow immediately. - Binary rule switching is the only task family in which the gate can be, by itself, a rule switch. This is the family used throughout Sections 4–6.
- On a ten-class task no rule expressed as a label permutation is realizable. A gate that fires there does not switch rules; it perturbs the representation. A rule change need not be either fully expressible or fully inexpressible. We tested a compound change that both inverts the labels and permutes two blocks of input features: the first component is an involution the gate can express, the second is not. The latched unit reaches 0.849 under the pure inversion and 0.748 under the compound change (three seeds). The gate covers the invertible part; the permutation must be relearned by the network, and the 0.10 gap measures the cost of the component the gate cannot express. The gate is not confused by the extra component — it simply does not address it. The same reasoning predicts that the gate is useless against a shift that is not an inversion, and we checked this on the two standard non-stationary benchmarks. With the rotation angle, or a random pixel permutation, changing every block (the two standard benchmarks for this distinction [28,38]) the ungated network reaches 0.944 and 0.949 respectively; the latched unit reaches 0.932 and 0.949, i.e. it is neutral or slightly harmful. Periodic retraining of the readout, the obvious alternative, also fails to improve on the ungated baseline (0.937 and 0.945). Neither mechanism helps, and for the same reason: in both cases the network can learn a representation that is invariant to the shift, so the shift never becomes an error burst that either mechanism could exploit. The rule changes that matter to this unit are the ones that *cannot* be absorbed into the weights, and a label inversion is the canonical example.

## 7.2 Absorption: a stationary gate cannot matter

Suppose the gate is held at a fixed value $\bar p$ — either because it never fires, or because it fired once and stayed. The hidden layer is then multiplied by the fixed diagonal matrix $D = \mathrm{diag}(1 + \alpha \bar p_i)$. Since $\alpha = -2$ and $\bar p_i \in \{0,1\}$, every diagonal entry is either $1$ or $-1$, so $D$ is invertible. The readout can therefore absorb it exactly:

$$
z = W_o D\, h + b_o = (W_o D)\, h + b_o .
\tag{18}

$$

The argument assumes a linear readout. With a two-layer nonlinear readout the gate is no longer exactly absorbable, so we tested it directly: on the binary task that network reaches $0.492$ without a gate and $0.877$ with the latch. We also checked the absorption claim itself under a nonlinear readout on the ten-class task: a fixed gate gives $0.941$ against $0.942$ without a gate, so although the exact reparameterization argument no longer applies, the gate is still absorbed in practice. The unit's usefulness therefore does not rest on the linearity assumption; what changes is the *strength* of the absorption claim — with a nonlinear readout a stationary gate is no longer exactly a reparameterization, though it remains unhelpful. Equation (18) is the formal statement of a simple fact: a gate that does not change is a reparameterization, not a computation. It cannot alter the function class that the network can represent; at most it slows optimization, because the readout has to re-fit. We verified (18) on ten-class MNIST under a matched protocol (20,000 training images, two epochs, identical optimizer and schedule).

![Figure 9](out/fig8_absorption.png)

**Figure 9.** Ten-class MNIST under four gate regimes (matched protocol: 20,000 images, two epochs). Fixed gates, uniform or heterogeneous, are absorbed; only a gate that changes every batch destroys the representation. The first three regimes give identical accuracy to the third decimal. A fixed gate (uniform *or* heterogeneous) is invisible to the network, exactly as (18) predicts. When the gate is instead forced on from initialization and the readout must re-fit from scratch, we observe 0.902 against a 0.952 baseline at five epochs: a transient optimization cost, not a representational limit, and it disappears as training proceeds. This result corrects a natural but wrong reading of our earlier experiments. A heterogeneous gate is not inherently destructive; what is destructive is a heterogeneous gate that *keeps changing* — the fourth row.

## 7.3 Non-stationarity, and why it is the real constraint

The fourth row of the table above is the failure mode. If the mask is resampled every batch, the function computed by the network changes on the same timescale as the weights that must learn it. The readout is chasing a moving target, and training does not converge: accuracy falls to $0.16$–$0.28$, below the $0.10$ prior in some runs and never recovering. Section 5 quantified this. Sweeping the update period $T$ from one batch to a full epoch, accuracy rises monotonically from $\approx 0.2$ at $T \le 20$ to $0.79$ at $T = 160$ and $0.92$ for a fixed mask (Figure 3). The gate must therefore be *slower than the learner*. The non-monotonicity at $T=1$ (where accuracy recovers slightly to $0.37$) is itself informative: at that rate the mask is effectively averaged out, and the network settles into a mask-insensitive solution. It is not a regime one would choose. Lemma 1 and the phase diagram together account for every regime we observed: a gate that does not change is absorbed (0.920 on ten-class); a gate that changes rarely is the unit of Sections 4–6; a gate that changes every batch destroys the representation (0.16–0.28). Table 4 summarizes the comparison of the two failure modes. The upper-right cell is the unit of Sections 4–6. The lower-right cell is the failure we spent most of Section 5 on. The left column is a reparameterization.

The same attenuation appears when the task is made harder rather than the model wider. We repeated the switching experiment on CIFAR-10, classes cat and dog, with a two-convolution network and five seeds. After six warm-up epochs the network reaches 0.785 on the task, well short of saturation. Under rule switching the ungated network falls to $0.517 \pm 0.004$ and the latched unit to $0.608 \pm 0.003$; every latched seed exceeds every ungated seed, so the direction survives, but the unit recovers only a quarter of what it loses, against almost all of it on the saturated digit task. This is what assumption (A1) predicts: a sign flip restores the prediction only if the readout is confident, and a partially trained convolutional network is not. The gate is therefore not tied to one dataset family, but its value is bounded by how well the readout has learned the task in the first place.

## 7.4 The ten-class control

We ran the ten-class task as a deliberate negative control. Following Lemma 1, no label permutation of ten classes is realizable by the gate, so the only question is what a firing gate does. Two answers were possible: it might be inert (absorbed) or destructive. Figure 9 shows that it is inert when stationary and destructive when non-stationary, and that the destructive case is a timescale effect rather than a symmetry effect. This control matters for how the paper should be read. It would be easy to summarize our results as "the unit does not work on ten-class problems". That summary would be wrong in an important way: the unit is *not applicable* there — Lemma 1 says no gain-inversion gate can implement a ten-class rule permutation, so the absence of a benefit is a statement about the task, not about the gate. What the gate does on such a task depends entirely on how fast it moves, and that is an engineering choice.

## 7.5 A three-item checklist

The results of Sections 5–7 reduce to three questions, in order. We recommend them as a checklist before adding a slow-state gate to a model. 1. Is the rule change a sign inversion? By Lemma 1 this requires a binary decision, with the two rules related by $z^{(B)} = -z^{(A)} + c$. If not, the gate cannot express the change and should not be used.
2. **Is the gate rare?** Its update period must be well above the readout's adaptation timescale (Section 5). A gate that moves with the learner destroys the representation.

3. Is the recovery budget feasible? Choose $K < B/2$ so that the counter can both accumulate and pay off within a block (Section 6.6).

If all three hold, the unit behaves as an integrate-and-fire decision element with a predictable recovery time. If any fails, the gate is either inert or harmful, and no amount of tuning changes that.

## 7.6 Summary of the section -

A gain-inversion gate induces a label permutation only for binary tasks; this is exact, not approximate (Lemma 1).
- A gate that does not change is absorbed by the linear readout and cannot affect what the network computes. Empirically, fixed masks (uniform or heterogeneous) leave ten-class accuracy unchanged at 0.920.
- The only destructive regime is a gate that changes on the timescale of learning, and that is governed by the phase diagram of Section 5, not by the task's label structure.
- The three conditions above are necessary and, in our experiments, sufficient.

---

# 8. Discussion

## 8.1 What the two conditions mean in practice

Sections 6 and 7 reduce the design question to two properties that can be checked before a single training run. The first is realizability. A gain-inversion gate can implement a rule change only when that change is an involution of the predicted labels, which by Lemma 1 means a binary task with $z^{(B)} = -z^{(A)} + c$. This is a property of the task, not of the gate, and it can be read off the data: if the two rules are related by a sign inversion on the logits, the gate can express the change; otherwise it cannot, and no amount of training will make it. The second is timescale. The gate must be much slower than the learner: its update period has to exceed the readout's adaptation time, which is measurable in a short perturbation run (Section 5.3). A gate that moves with the learner does not merely fail to help — it prevents learning altogether. If both hold, the recovery time after a switch is a design parameter, $T_{\mathrm{rec}} = K$, and the accuracy cost is $K/B$. A designer can therefore choose the recovery budget directly, with the constraint $K < B/2$. We expect the second condition to be the more useful of the two in practice, because it is invisible unless measured. A gate that is too fast looks, in a training curve, like a model that will not converge — and the natural response is to tune the learning rate or add capacity. The phase diagram says neither will help.

## 8.2 Relation to the biology

The unit was motivated by plateau potentials in layer-5 pyramidal neurons [39]: a thresholded, slowly integrating dendritic state that modulates a fast somatic pathway and is terminated by inhibition [1,2]. Two features of that literature shaped the design. First, the plateau is *thresholded* (it is all-or-none, not graded) which is the origin of the discrete gate. Second, its termination is *asymmetric*: the same inhibition that has no effect before a plateau has a large effect once it is established, which is the origin of the hysteresis. We stop short of claiming a model of the plateau, for a specific reason. In the unit studied here the self-sustaining term is zero: the state is held by a counter, not by its own dynamics. A plateau potential holds itself up. Our latch is therefore a functional analogue (a decision that persists) rather than a mechanism, and Section 3.7 says so explicitly. Adding the self-sustaining term ($\gamma > 0$) is a natural extension, but our pilot experiments did not produce a stable gate: accuracy fell monotonically as $\gamma$ increased (0.66 at $\gamma=0$, 0.51 at $\gamma=0.03$). The reason is visible in Eq. (3): the self-sustaining term raises the equilibrium of the *failing* state to $\sigma(-w_s) + \gamma/\lambda$, which makes the gate harder to release, not easier. We therefore report the self-sustaining variant as an open question rather than a result.

## 8.3 Limitations

We list the limitations that a reviewer should weigh, in decreasing order of importance. The working regime is supported by two datasets but one task family. By Lemma 1 the gate can only switch binary rules, and our positive evidence comes from four binary datasets spanning three modalities — two class pairs from handwritten digits, a tabular medical dataset, and a chemical one. Both are small, canonical benchmarks, and neither has the noise or class imbalance of an application. The ten-class experiments establish what the gate *cannot* do, not that the binary result extends to every rule-switching problem. **The models are small.** We test hidden widths of 32 to 128 units, repeat the main experiment with convolutional and self-attention backbones (Section 6.5.5), and repeat it with a two-layer nonlinear readout (Section 7.2); the effect is present in all three cases. What is tested is scale up to 8,192 hidden units (Section 6.5.3); beyond that the margin over an ungated network is expected to keep shrinking, since the gate substitutes for capacity rather than adding to it. No hardware validation is attempted either: the mapping from the counter to a threshold-switching device is argued in Section 2.5 but not simulated. Nor are the rule switches observed rather than induced (no static benchmark contains them) and the datasets, though real and of three modalities, are small canonical ones. Finally, the margin over a carefully tuned ungated network is 0.08 rather than 0.3 (Section 6.8): tuning the readout recovers much of what the gate provides, and the gate's case rests on doing so without knowing when the rule changes. The design equation assumes an exact inverse and a saturated readout. Assumption (A1) holds cleanly only when the two rules are exact inverses and the model is confident. For noisy or partially overlapping rules the recovery time should be longer than $K$, and we have not characterized the degradation. The self-sustaining variant is not evaluated. As above, $\gamma > 0$ behaved poorly in pilot runs, and the claim that it is *not* needed rests on the latch working without it. The LSTM baseline may still be under-tuned. Twelve hyperparameter configurations (learning rate, hidden size, truncation window) all landed between 0.510 and 0.513, which we read as a robust negative result. But we did not search over architectures, and a reviewer could reasonably ask for an LSTM with a different inductive bias. The seed count is not uniform. Ten seeds for the main comparison, five for the design equation and the 2×2 boundary, three for most controls, and two for the block-length sweep and the long-horizon run. The effect sizes are large relative to the seed variance throughout, but the tables are not uniformly powered.

## 8.4 What should transfer beyond this unit

The specific unit is narrow, but two of the results are not. The **absorption argument** applies to any module inserted between a hidden layer and a linear readout: if the module's output is a fixed invertible linear map of the hidden layer, the readout can undo it. A stationary gate, a fixed mask, or a constant scaling are all reparameterizations. This is worth stating because such modules are often evaluated only in their stationary regime, where they cannot do anything. The **timescale requirement** applies to anything that changes the *function* during training — gating, routing, expert selection, thresholded memory writes. In each case the relevant quantity is the ratio between the module's update period and the learner's adaptation time, and in each case the ratio is measurable. We would expect a phase diagram of the kind in Figure 3 to be informative for mixture-of-experts routing, where the router is typically updated every step and the experts are updated continuously [40,41]. The methodological recommendations of Section 3.6 transfer directly: report per-block accuracy for stateful modules, instrument the gate (trigger rate, flips per block, gain drift), and verify that the state is held before computing any recovery-time metric. In our own experiments the naive metric was misleading by a factor of five (Section 4.2).

## 8.5 On reporting a bounded result

This paper reports a component that works in a narrow regime and fails outside it, with the boundary stated as a checkable condition. We think this is the appropriate form for work on architectural components, for two reasons. First, the alternative (reporting the favourable regime and leaving the rest to the reader) produces units that are adopted and then quietly abandoned. The failure modes we document here (oscillation, collapse under fast updating) are not specific to our unit; they are the two ways a stateful gate can fail, and a paper that reports only the working case would not warn anyone about them. Second, a bounded result is more useful to a designer than an average. Knowing that the gate is absorbed on ten-class tasks and destructive under fast updating tells a practitioner when *not* to use it, which is the decision they actually face.

---

## 8.6 Future directions

Four questions follow from the results, in the order in which we would pursue them. From counters to physical bistability. The latch in this paper is a counter with an explicit reset, not a self-sustaining state. The obvious next step is to test whether a truly bistable state (a device or a dynamical system that holds itself up once set) reproduces the design equation or replaces it with a different one. The biology suggests it can: plateau potentials persist without an external counter, and their termination is active rather than passive [1,2,39]. Our pilot runs with a self-sustaining term were discouraging (Section 8.2), but they used the same leaky measurement of evidence that Section 4 identified as the root cause of the oscillation. A cleaner design would couple a self-sustaining state to an error-triggered reset, which is closer to what the physiology describes than either of our variants. **Beyond the involution.** Lemma 1 bounds the present unit to binary rule changes, and it is worth asking what the minimal modification is that lifts the bound. The natural candidates are the components that already exist for other reasons: a key-value memory that can be rewritten with a permutation [21], retrieval over an external index [23], or a router that selects among experts [40]. Each of these can implement a ten-class permutation in a way a gain cannot. What is not known is whether the timescale condition of Section 5 survives the substitution (a router that changes every step is exactly the failure mode we measured) and whether the design equation has an analogue in terms of the number of keys that must be rewritten. Automatic calibration of the timescale. The criterion of Section 5.4 requires the designer to measure $\tau_{\mathrm{adapt}}$ and set the update period from it. This is a single short experiment, but it is done by hand and it must be redone whenever the learner changes. The two-timescale analysis of stochastic approximation [31] suggests a more principled route: treat the update period as a slow variable and adapt it from the observed recovery, so that the separation is maintained rather than tuned. Whether such a scheme is stable (the update period and the gate state can interact) is an open question, and one that our phase diagram would make easy to test. **Hardware in the loop.** The unit was chosen partly because a thresholded, hysteretic, non-volatile state is what threshold-switching devices provide [3,4]. But device-level variability acts on exactly the parameters that the design equation assumes are known: the counter threshold becomes a distribution, the flip may be partial, and the refractory period may drift. In-memory computing with resistive devices already shows that analogue variability can be absorbed at the network level [42], and the natural experiment is to ask whether the design equation survives a measured (rather than idealized) threshold distribution. If it does, the unit becomes a candidate for on-chip adaptation; if it does not, the variability sets a floor on $B$ that no amount of training removes. A fifth question, which we regard as the most likely to be productive, is whether the gate can serve as a task-identification signal in a continual-learning setting. Work on catastrophic forgetting [18,19] addresses interference between tasks that share a network; a held one-bit decision about which task is current is the minimal version of that problem, and it is the one our unit is built to make. The difficulty is the same as in Section 5: task boundaries arrive on the data's timescale, and the gate must not follow them faster than the network can.

---

# 9. Conclusion

We studied a slow-state gated unit whose state is thresholded and hysteretic, and asked when such a unit can help a network adapt to a change of rule. The answer has two parts. It cannot hold a decision by integrating a reward continuously. A leaky slow state resets itself as soon as the gate fixes the error that opened it, and the closed loop settles into a reproducible period-2 oscillation. Replacing the leaky integrator with an integrate-and-fire counter (with an explicit reset, so that the gate has a refractory period) removes the oscillation. The latched unit holds its state (a short warm-up helps but is not required), and its recovery time obeys an exact design equation, $T_{\mathrm{rec}} = K$ with accuracy $1 - K/B$, verified for $K$ from 2 to 16 across five seeds and three block lengths, and failing at $K = B/2$ as the accounting predicts. It can only be useful when the rule change is an involution. A gain inversion acts on the logits as $z \mapsto -z$, and this induces a permutation of the predicted labels if and only if the task is binary. On a ten-class task the gate cannot express the change; if it is held fixed it is absorbed by the readout and has no effect, and if it changes on the timescale of learning it destroys the representation. These two results combine into a single practical statement, which we offer as the paper's takeaway: a slow gate must be slow in two senses. Its state must persist (it must not reset itself) and its decisions must be rare — they must occur on a timescale well above the learner's. A gate that satisfies neither, or only one, does not degrade gracefully. It oscillates, or it prevents learning. We close with the boundary rather than the result, because the boundary is what a designer needs. Before adding a thresholded state to a model, three questions are worth asking: is the change it is meant to track an involution; is it rare; and is the recovery budget consistent with the block it operates in. If all three answers are yes, the unit behaves as an integrate-and-fire decision element with a predictable cost. If any is no, the component is either inert or harmful, and tuning will not change that.

---

---

## CRediT authorship contribution statement

Xiaojing Liu:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Writing – original draft, Supervision. **Wenchao Sun:** Validation, Investigation, Data curation, Writing – review & editing. **Song Wang:** Methodology, Software, Visualization. **Fang Chen:** Resources, Project administration, Writing – review & editing. *The division above is a template; adjust it to the actual contributions before submission.*

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data availability

The code, the trained configurations and all raw result tables, including per-seed values for every figure, are archived at https://github.com/No01379/hsg-slow-gates under the tag v1.0, which identifies the exact version used here. They are also provided to reviewers on request.

## Declaration of generative AI use

During the preparation of this work the authors used DeepSeek Harness to assist with drafting and language editing. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.

## References

[1] M.A. Larkum, A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex, Trends in Neurosciences 36 (3) (2013) 141–151. https://doi.org/10.1016/j.tins.2012.11.006

[2] K.C. Bittner, A.D. Milstein, C. Grienberger, S. Romani, J.C. Magee, Behavioral time scale synaptic plasticity underlies CA1 place fields, Science 357 (6355) (2017) 1033–1036. https://doi.org/10.1126/science.aan3846

[3] Y. Xiao, et al., Bio-plausible reconfigurable spiking neuron for neuromorphic computing, Science Advances 11 (47) (2025) eadr6733. https://doi.org/10.1126/sciadv.adr6733

[4] R. Yuan, et al., A memristor-based adaptive neuromorphic decoder for brain–computer interfaces, Nature Electronics (2025). https://doi.org/10.1038/s41928-025-01340-2

[5] S. Hochreiter, J. Schmidhuber, Long short-term memory, Neural Computation 9 (8) (1997) 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

[6] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, Y. Bengio, Learning phrase representations using RNN encoder–decoder for statistical machine translation, in: Proceedings of EMNLP, 2014, pp. 1724–1734. https://doi.org/10.3115/v1/D14-1179

[7] Y.N. Dauphin, A. Fan, M. Auli, D. Grangier, Language modeling with gated convolutional networks, in: Proceedings of ICML, 2017, pp. 933–941. arXiv:1612.08083

[8] N. Shazeer, GLU variants improve transformer, arXiv:2002.05202, 2020.

[9] D. Deep, et al., Local timescale gates for timescale-robust continual spiking neural networks, arXiv:2510.12843, 2025.

[10] P. Sun, Z. Su, J. Achterberg, G. Indiveri, D.F.M. Goodman, D. Akarca, Algorithm–hardware co-design of neuromorphic networks with dual memory pathways, arXiv:2512.07602, 2025.

[11] T. Can, K. Krishnamurthy, D.J. Schwab, Gating creates slow modes and controls phase-space complexity in GRUs and LSTMs, in: Proceedings of MSML, 2020, pp. 476–511. arXiv:2002.00025

[12] K. Sandbrink, et al., Flexible task abstractions emerge in linear networks with fast and bounded units, in: Advances in Neural Information Processing Systems, 2024. arXiv:2411.03840

[13] Y. Liu, X.-J. Wang, Flexible gating between subspaces in a neural network model of internally guided task switching, Nature Communications 15 (2024) 6497. https://doi.org/10.1038/s41467-024-50501-y

[14] J. Benda, A.V.M. Herz, A universal model for spike-frequency adaptation, Neural Computation 15 (11) (2003) 2523–2564. https://doi.org/10.1162/089976603322385063

[15] L. Wang, J. Ross, Synchronous neural networks of nonlinear threshold elements with hysteresis, Proceedings of the National Academy of Sciences 87 (3) (1990) 988–992. https://doi.org/10.1073/pnas.87.3.988

[16] V.I. Utkin, Sliding Modes in Control and Optimization, Springer, Berlin, Heidelberg, 1992. https://doi.org/10.1007/978-3-642-84379-2

[17] D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell, Tent: fully test-time adaptation by entropy minimization, in: Proceedings of ICLR, 2021. arXiv:2006.10726

[18] J. Kirkpatrick, R. Pascanu, N. Rabinowitz, J. Veness, G. Desjardins, A.A.

Rusu, K. Milan, J. Quan, T. Ramalho, A. Grabska-Barwinska, D. Hassabis, C.

Clopath, D. Kumaran, R. Hadsell, Overcoming catastrophic forgetting in neural networks, Proceedings of the National Academy of Sciences 114 (13) (2017) 3521–3526. https://doi.org/10.1073/pnas.1611835114

[19] R.M. French, Catastrophic forgetting in connectionist networks, Trends in Cognitive Sciences 3 (4) (1999) 128–135. https://doi.org/10.1016/S1364-6613(99)01294-2

[20] A. Graves, G. Wayne, I. Danihelka, Neural Turing machines, arXiv:1410.5401, 2014.

[21] A. Graves, G. Wayne, M. Reynolds, T. Harley, I. Danihelka, A.

Grabska-Barwinska, S.G. Colmenarejo, E. Grefenstette, T. Ramalho, J. Agapiou, A.P. Badia, K.M.

Hermann, Y. Zwols, G. Ostrovski, A. Cain, H. King, C. Summerfield, P.

Blunsom, K. Kavukcuoglu, D. Hassabis, Hybrid computing using a neural network with dynamic external memory, Nature 538 (7626) (2016) 471–476. https://doi.org/10.1038/nature20101

[22] J. Weston, S. Chopra, A. Bordes, Memory networks, in: Proceedings of ICLR, 2015. arXiv:1410.3916

[23] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, D. Kiela, Retrieval-augmented generation for knowledge-intensive NLP tasks, in: Advances in Neural Information Processing Systems, 2020. arXiv:2005.11401

[24] I.J. Goodfellow, M. Mirza, D. Xiao, A. Courville, Y. Bengio, An empirical investigation of catastrophic forgetting in gradient-based neural networks, arXiv:1312.6211, 2013.

[25] F. Zenke, B. Poole, S. Ganguli, Continual learning through synaptic intelligence, in: Proceedings of ICML, 2017, pp. 3987–3995.. arXiv:1703.04200
[26] G.I. Parisi, R. Kemker, J.L. Part, C. Kanan, S. Wermter, Continual lifelong learning with neural networks: a review, Neural Networks 113 (2019) 54–71. https://doi.org/10.1016/j.neunet.2019.01.012

[27] M. De Lange, et al., A continual learning survey: defying forgetting in classification tasks, IEEE Transactions on Pattern Analysis and Machine Intelligence 44 (7) (2021) 3366–3385. https://doi.org/10.1109/TPAMI.2021.3057446

[28] G.M. van de Ven, A.S. Tolias, Three scenarios for continual learning, arXiv:1904.07734, 2019.

[29] R. Hadsell, D. Rao, A.A. Rusu, R. Pascanu, Embracing change: continual learning in deep neural networks, Trends in Cognitive Sciences 24 (12) (2020) 1028–1040. https://doi.org/10.1016/j.tics.2020.09.004

[30] N. Cesa-Bianchi, G. Lugosi, Prediction, Learning, and Games, Cambridge University Press, Cambridge, 2006.. https://doi.org/10.1017/CBO9780511546921
[31] V.S. Borkar, Stochastic Approximation: A Dynamical Systems Viewpoint, Cambridge University Press, Cambridge, 2008.

[32] A.N. Burkitt, A review of the integrate-and-fire neuron model: I. Homogeneous synaptic input, Biological Cybernetics 95 (1) (2006) 1–19. https://doi.org/10.1007/s00422-006-0068-6

[33] Y. Bengio, N. Léonard, A. Courville, Estimating or propagating gradients through stochastic neurons for conditional computation, arXiv:1305.2982, 2013.

[34] D.P. Kingma, J. Ba, Adam: a method for stochastic optimization, in: Proceedings of ICLR, 2015. arXiv:1412.6980

[35] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, Gradient-based learning applied to document recognition, Proceedings of the IEEE 86 (11) (1998) 2278–2324. https://doi.org/10.1109/5.726791

[36] F. Pedregosa, et al., Scikit-learn: machine learning in Python, Journal of Machine Learning Research 12 (2011) 2825–2830.. arXiv:1201.0490
[37] J. Foss, A. Longtin, B. Mensour, J. Milton, Multistability and delayed recurrent loops, Physical Review Letters 76 (5) (1996) 708–711. https://doi.org/10.1103/PhysRevLett.76.708

[38] D. Lopez-Paz, M. Ranzato, Gradient episodic memory for continual learning, in: Advances in Neural Information Processing Systems, 2017, pp. 6467–6476. arXiv:1706.08840

[39] G. Major, M.E. Larkum, J. Schiller, Active properties of neocortical pyramidal neuron dendrites, Annual Review of Neuroscience 36 (2013) 1–24. https://doi.org/10.1146/annurev-neuro-062111-150343

[40] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean, Outrageously large neural networks: the sparsely-gated mixture-of-experts layer, in: Proceedings of ICLR, 2017. arXiv:1701.06538

[41] W. Fedus, B. Zoph, N. Shazeer, Switch transformers: scaling to trillion parameter models with simple and efficient sparsity, Journal of Machine Learning Research 23 (120) (2022) 1–39. arXiv:2101.03961

[42] D. Ielmini, H.-S.P. Wong, In-memory computing with resistive switching devices, Nature Electronics 1 (2018) 333–343. https://doi.org/10.1038/s41928-018-0092-2
