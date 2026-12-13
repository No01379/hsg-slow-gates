# When does a slow-state gate work? Placement, timescale and detection cost

**Xiaojing Liu**$^{a,*}$, **Wenchao Sun**$^{b}$, **Song Wang**$^{b}$, **Fang Chen**$^{b}$

$^{a}$ School of Physics and Information Science, Shaanxi University of Science and Technology, Xi'an, Shaanxi, 710021, China

$^{b}$ Northwest Institute of Mechanical and Electrical Engineering, Xianyang, Shaanxi, China

$^{*}$ Corresponding author. E-mail: liuxiaojing@sust.edu.cn

*Equation, figure and table numbers are global and follow order of appearance. Supplementary material accompanies this manuscript (Supplement).*

## Abstract

Gated units that hold a state across trials promise adaptation to a changing rule without retraining. We ask what such a unit buys and where it fails, using binary rule inversion as a controlled probe and keeping the scale laptop-sized throughout. Much of the apparent benefit reflects an under-tuned baseline: raising the readout learning rate from 1e-3 to 1e-1 lifts an ungated network from 0.563 to 0.809, and a gated linear unit (no cross-trial state) reaches 0.810, so neither adds a measurable gain over a tuned ungated baseline. A discrete latch reaches 0.899, i.e. 0.089 above the strongest tuned baseline (0.810) and 61% of the way to an oracle told when the rule changes (0.956). The latch is a cumulative-sum change detector: its latency depends on a threshold K and on the excess error of a misaligned block, and its accuracy follows from both; we verify the relation for K from 2 to 20, where it holds while the recovery is short compared with the block, and confirm the predicted onset of false detections once the aligned error rate exceeds a reference value. Detection is the primary bottleneck when the change cannot be absorbed by the readout: given the same decision, three actions differ by 0.042 (flipping the gain 0.899, switching to a second readout head 0.888, resetting the readout 0.857), all far above the tuned baseline, whereas updating the readout by policy gradient from the same scalar feedback stays near chance (0.531 against 0.906 in that setting).



**Keywords:** slow-state gating; hysteresis; timescale separation; non-stationary learning; continual learning; neuromorphic computing 

**Highlights**
- A leaky gate is opened by its own success, which the inversion then destroys.
- Gates that update as fast as the learner destroy training.
- An integrate-and-fire counter holds the state, with recovery time equal to $K$.
- Gain inversion implements a rule change only for binary tasks.
- Recovery is $K/(q-r)$; the block budget fails near $K = (q-r)B/2$.

---

# 1. Introduction

A network that has learned a rule is not usually asked to keep it forever. Rules change: a classification criterion is revised, a controller switches mode, a task is resumed after an interruption with a different convention. Retraining is the standard answer, and it is a poor one when the change is small, frequent, or must be handled within a session. What one wants instead is a component that notices the change, holds a decision about it, and lets the rest of the network adapt around that decision. A slow state is the natural candidate. If a small set of variables integrates evidence over trials, crosses a threshold, and then persists, the network can treat the resulting state as a context signal: the fast pathway keeps its weights, and only the interpretation of its output changes. The idea has a biological precedent — plateau potentials in pyramidal neurons [1,2] are thresholded, persist for hundreds of milliseconds, and modulate a fast somatic pathway — and it has an engineering precedent in the threshold-switching behavior of emerging memory devices [3,4]. This paper is about the gap between that idea and a working component. We study a minimal instantiation, which we call a hysteretic slow-state gate: a slow state integrates a scalar reward, a per-channel hysteresis decides when the state has crossed, and the resulting binary gate inverts the gain of a hidden layer. The unit is small enough to analyze and strong enough to have a definite failure mode. Our question is not whether it can be made to work on a benchmark, but when it can work at all, and what it costs when it does.

## 1.1 Three things a gate must do

A gate that reacts to a change of rule must do three things, and they are in tension. It must **detect** the change. This is the easy part: any integrator of errors will drift when the rule changes, and crossing a threshold is a matter of choosing one. It must **hold** the decision. This is harder than it looks. The evidence that drives a gate is produced by the model the gate controls, and acting on it is supposed to change it. A gate that integrates its evidence continuously therefore destroys its own justification, whichever direction the integration runs: it acts, the act removes the signal that justified it, and the integrator returns to where it started. Which of the two outcomes opens the gate is a sign convention (Section 3.2); the self-defeat is not. It must release at the right time and not before. A gate that never changes is not a gate; but a gate that changes whenever the evidence fluctuates subjects the network to a function that moves as fast as the weights that must fit it. Our two failure modes correspond to the last two requirements, and they are independent. Section 4 shows that the leaky gate fails at holding: it produces a reproducible period-2 oscillation, with per-block accuracy alternating between ceiling and chance (overall $0.585$ on a binary rule-switching task, against $0.563$ without a gate). Section 5 shows that a gate which holds its state and still changes too often fails at releasing: on a ten-class task its accuracy collapses to 0.18–0.22, and the collapse is governed not by the task's label structure but by the ratio between the gate's update period and the readout's adaptation time.

## 1.2 What we propose

Both failures have the same remedy in outline: separate the timescale of the decision from the timescale of the evidence. We replace the leaky integrator with an integrate-and-fire counter (errors accumulate, a threshold flips the gate, and the counter resets, giving the gate a refractory period) and we optionally precede adaptation with a short warm-up in which the gate is inert and the readout learns the base mapping. The resulting unit holds its state. On a binary rule-switching task it reaches 0.899 against 0.563 for an ungated network at the default learning rate and 0.809 at a tuned one; an oracle that knows where the rule changes reaches 0.956. Measured as a gain over the ungated network, the gate recovers 85% of what the oracle obtains; measured over the tuned baseline it closes $61%$ of the remaining gap. We prefer the absolute numbers to either ratio (Section 6, Figure 8). More usefully, its recovery time is predictable: after a rule switch, the counter reaches its threshold after $T_{\mathrm{rec}} \approx K/(q - r_{\mathrm{ref}})$ batches, where $K$ is the threshold and $q$ and $r_{\mathrm{ref}}$ are the misaligned error rate and the counter's reference rate, so the block accuracy is $(1-q_0) - (q-q_0)T_{\mathrm{rec}}/B$. We verify this design equation for $K = 2 \ldots 20$ over three seeds, identify the regime in which the block length censors the recovery, and give the null-drift condition under which the counter does not fire on its own.

The result we did not expect, and the one we would put first, concerns placement rather than dynamics. A gate that multiplies hidden units by signs applies a diagonal matrix, and no number of channels, bits or hysteresis levels turns a diagonal matrix into a permutation of classes: it can express exactly one relabelling, the binary swap. A gate that instead acts on the class axis, applying a $C \times C$ permutation to the logits, expresses any of the $C!$ relabellings. On a three-class task whose rule cycles through all six permutations, with the two gates given identical oracle knowledge of when the rule changes, the sign gate reaches $0.645$ and the permutation gate $0.989$. The limitation of the unit studied here is therefore not that its state is too simple or its threshold badly chosen. It is that the gate was placed on the wrong axis for anything beyond two classes, and no amount of state, hysteresis or counting fixes a gate in the wrong place.

## 1.3 Where the gate can work at all

The design equation is conditional, and the condition turns out to be sharp. A gain inversion acts on the logits as $z \mapsto -z$; this induces a permutation of the predicted labels if and only if the task is binary. For more than two classes, negation maps the most likely class to the least likely one, which is not a rule change at all. Two consequences follow, and we verify both. A gate that does not change is **absorbed**: because the readout is linear, a constant diagonal gain can be undone exactly, so a stationary gate is a reparameterization rather than a computation. On ten-class MNIST a fixed gate (uniform or per-channel) leaves accuracy at $0.924$ and $0.933$ against $0.923$ with no gate, all under the same protocol. A gate that *does* change, on a task where the change is not an involution, is **not applicable**. This is a statement about the task, not a defect of the gate, and the distinction matters for how our results should be read: the ten-class experiments are a control, not a failure.

## 1.4 Contributions

Hysteresis, thresholding, counters and gain modulation are all old, and we cite the work that introduced each. What we study is what happens when they are combined into a gate that has to decide *when* to act and hold that decision. The paper makes three claims.

1. **Much of the apparent benefit of gating comes from an under-tuned baseline.** On the controlled stream, raising the readout learning rate from $10^{-3}$ to $10^{-1}$ lifts an ungated network from $0.563$ to $0.809$, and a gated linear unit trained the same way reaches $0.810$: the gated linear unit carries no cross-trial state, so neither adds a measurable gain over a properly tuned ungated baseline. A discrete latch reaches $0.899$, which is $0.089$ above the strongest tuned baseline ($0.810$) and $61%$ of the way to a same-action oracle at $0.956$.

2. **The latch is a CUSUM detector with a derivable latency law.** Writing $q_0$ for the error rate of an aligned block, $q$ for that of a misaligned one, $r_{\mathrm{ref}}$ for the counter's reference rate and $B$ for the block length, the recovery time is $T_{\mathrm{rec}} \approx K/(q - r_{\mathrm{ref}})$, the block accuracy is $(1 - q_0) - (q - q_0)T_{\mathrm{rec}}/B$, and the gate is worth using while $K < (q - r_{\mathrm{ref}})B/2$. We verify the law for $K$ from 2 to 20, and confirm the predicted onset of false detections once $q_0$ exceeds $r_{\mathrm{ref}}$: no false flip for $q_0 \le 0.313$, and $10.4$, $4.0$ and $1.8$ flips per epoch at $q_0 = 0.485$ for $K = 2, 5, 10$.

3. **Detection is the primary bottleneck, and the action is secondary.** Given the same decision, three detector-driven actions land within $0.042$ of one another — flipping the gain ($0.899$), switching to a second readout head ($0.888$), resetting the readout ($0.857$) — all far above the tuned baseline. Policy-gradient updating of the readout, rather than deciding the gate, does not work in this setting: with the same scalar evaluative feedback, a policy gradient with a moving-average baseline and a learning-rate sweep stays near chance ($0.531$), against $0.906$ for the latch in that setting.

A further boundary is worth stating but is not one of our main claims, because it follows from linear algebra rather than from the dynamics: a gate placed on the hidden axis can express at most a relabelling of two classes, whereas a gate on the class axis can express all of them. Section 7.1.1 gives the argument and the measurement.

We claim novelty for the combination of these claims and for the numbers attached to them, not for the components. Where a result follows from a definition, we say so; where the evidence covers a single task family, we say that too.

## 1.5 Scope and organization

The paper is a characterization, not an architecture proposal, and we state its scope in three sentences so that it cannot be read as a claim it does not make. First, the task family is deliberately narrow: binary rule inversion on small benchmarks, used as a controlled probe because the failure modes are exactly predictable there. We do not claim that the numbers transfer to large-scale or multi-class continual learning, and Section 8.4 lists where they are known not to. Second, the compute budget is a laptop-scale CPU: models of 32 to 128 hidden units in the main experiments (a separate sweep goes to 512), tens of thousands of examples, and no pretraining; the claims are about mechanism, and the scale is deliberately the smallest at which the mechanism can be isolated. Third, the unit is not a model of the cortical plateau potential: the self-sustaining term is set to zero, the persistence in our design comes from a counter rather than from the state itself (Section 3.7, Section 8.3), inputs are static vectors, and there is no spike coding and no within-trial dynamics. Section 2 situates the work in four literatures. Section 3 defines the unit, the three gate variants and the evaluation protocol, including the health checks that we found necessary. Section 4 analyzes the first failure, Section 5 the second, Section 6 the fix and its design equation, and Section 7 the realizability boundary. Section 8 discusses implications, relation to the biology, and limitations; Section 9 concludes. Our takeaway is deliberately narrow and, we hope, portable: what such a gate buys is the decision of *when* to act, and what it costs is the delay of that decision. The state must persist (it must not reset itself), the change must be one the readout cannot absorb, and the gate must sit on an axis where the change is expressible. A component that satisfies none of these does not degrade gracefully: it oscillates, or it prevents learning, or it is silently inert.

---

# 2. Related work

Four literatures bear on this paper: gated and slow-state units, hysteresis in neural models, adaptation at test time, and timescale separation in learning. We take them in turn and state, for each, what this paper does and does not claim relative to it.

## 2.1 Gated and slow-state units

Gating is the standard mechanism by which a recurrent network controls its own state. The LSTM [5] and the GRU [6] use input, forget and output gates to decide what to write, keep and read; the gated linear unit [7] and its variants [8] apply the same idea to feed-forward layers, multiplying one linear projection by a sigmoid of another. In all of these the gate is a *learned continuous function of the current input*; it has no state of its own and no threshold. Two recent lines add a state to the gate, both in spiking networks. LT-Gate [9] is a neuron model in which each unit tracks its input on a fast and a slow timescale in parallel and a learned gate locally adjusts the influence of the two; it is aimed at continual learning on neuromorphic hardware and is evaluated on retention and spiking accuracy. DMP [10] gives each layer of a spiking network a compact low-dimensional state that summarizes recent activity and is reinjected to modulate spiking dynamics, with an accompanying near-memory-compute design. Both are genuine slow states, and in both the gate is a continuous function of that state: it can be anywhere between fully open and fully closed. Neither is evaluated as a decision that must be held, and neither reports a failure mode. The unit studied here differs in one respect that turns out to matter, and the difference is the subject of the paper: its gate is **discrete and hysteretic**. We also differ in the kind of claim we make. Both [9] and [10] argue that their gate *helps*; we ask *when a gate of this kind can work at all*, and we report the answer as a boundary rather than a benchmark gain. The state must cross an upper threshold to open and a lower threshold to close, and between the thresholds it holds its previous value. This is what makes the unit capable of "deciding" rather than "modulating", and it is also what makes it fragile: the discrete transition has to happen at the right time, and the state has to hold afterwards. Sections 4–7 are about those two requirements. We do not claim that a hysteretic gate is generally better than a continuous one. Our results say the opposite in an important sense: on a ten-class task the gate is absorbed by the readout and contributes nothing (Section 7.2), and even where it works, it works only under an involution condition (Section 7.1). What we contribute is the characterization. A third line studies gating as the mechanism by which a network segments a stream of experience into tasks. Can et al. [11] analyze the spectrum of the state-to-state Jacobian in GRUs and LSTMs and show that gates create slow modes and control the complexity of phase space, which is part of why they improve trainability. Sandbrink et al. [12] show that in a linear gated network with fast, non-negative and bounded gates, gradient descent produces modules for the tasks encountered and a gate layer that selects among them, and that switching accelerates with longer curriculum blocks. Liu and Wang [13] model internally guided task switching as gating between subspaces of a recurrent network. These results are the positive counterpart of ours: they show that gates *can* implement task switching when they are continuous and learned, whereas we ask what happens when the gate is discrete and updated too often. The two accounts converge on one point (the timescale of the gate relative to the network matters) approached from success in their case and from failure in ours.

## 2.2 Hysteresis and bistability

Hysteresis is a standard ingredient in neuron models — adaptive thresholds, spike-frequency adaptation [14], and bistable membrane models all use a state-dependent threshold — and it has been in network models for as long as it has been in single neurons: Wang and Ross [15] showed that hysteretic threshold elements improve the capacity and noise robustness of associative memory — and in control theory it is the canonical way to prevent a switch from chattering around a decision boundary [16]. In machine learning it appears mostly as an implementation detail (e.g. hard thresholds with straight-through estimators) rather than as a modeling choice. Our use is closer to the control-theoretic one: the hysteresis band exists to make the gate's state persist against noise in the evidence. Section 4 shows that hysteresis alone is not enough for persistence, because the *evidence* can reverse even when the noise does not: once the gate has fixed the error that opened it, the leaky state drifts back and the gate closes again. What is needed is a state that does not integrate the reward continuously — which is why Section 6 replaces the leaky integrator with a counter.

## 2.3 Adaptation at test time and continual learning

A network that must adapt to a change of rule without retraining is a test-time adaptation problem. The standard approaches adjust normalization statistics or a small set of parameters using a self-supervised objective [17], or protect important weights against interference [18,19]. These methods assume the *input distribution* shifts while the task stays fixed. Our setting is the dual: the input distribution is stationary and the *label rule* changes. That distinction matters for what a solution can look like. Test-time adaptation can rely on the model's own predictions being mostly right, because the shift is in the inputs; a rule change makes the model's predictions systematically wrong exactly when adaptation is needed. This is why the unit in this paper cannot use a self-supervised signal, and why the reward signal (and its granularity) becomes a design variable (Section 6.7). Memory-augmented networks [20,21,22,23] address a different problem again: storing knowledge across tasks. The slow state here stores a single bit (which of two rules is currently in force) and the paper is about when that bit can be set correctly and kept, not about what to store. Continual learning provides the vocabulary and the benchmarks for this setting. Catastrophic forgetting was characterised early [19,24], and its standard remedies (regularisation [18,25], replay, and dynamic architectures) are surveyed in [26,27]. Protocol matters as much as method: whether a task boundary is known, and whether task identity is available at test time, changes what a method can do [28,29]. The unit here assumes the hardest of these settings: boundaries are unknown and only a scalar reward carries information about them, which is the assumption that classical online learning treats formally [30].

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
z_t = W_o\left(\left(1 + \alpha\, p_t\right) \odot u_t\right) + b_o \in \mathbb{R}^{C},
\tag{2}

$$

where $\varphi$ is the ReLU, $n$ is the width of the hidden layer, $C$ is the number of classes, $p_t \in \{0,1\}^{n}$ is the gate, $\alpha$ is a scalar gain parameter, and $\odot$ is the elementwise product.

![Figure 1](out/fig_schematic.png)

**Figure 1.** The unit. A fast pathway produces $u_t$; a binary gate inverts its gain; a linear readout produces the logits. The gate is driven by a slow state, in two variants: the leaky integrator of Eq. (3) and the counter latch of Eqs. (5)–(6). The gate multiplies the *post-activation* hidden layer. This placement matters: because the readout is linear, a constant gate is absorbed exactly (Section 7.2), and the only non-redundant action the gate can have is a change. Two consequences follow, and we adopt both as design decisions rather than accidents.
- **The gate is global.** $\alpha$ is a scalar, so the gate either inverts the whole hidden layer or leaves it alone. A per-channel gain would be an arbitrary diagonal matrix, which the readout absorbs; it would add parameters without adding expressivity. Lemma 1 in Section 7.1 makes the same point from the label side: a global inversion is the only gain action that can implement a rule change
- The useful value of $\alpha$ is $-2$. With $p = 1$ the layer is multiplied by $-1$; with $p = 0$ it is unchanged. Intermediate values are representable but, as we show in Section 6, they only slow the readout's compensation. Everything that the unit *does* therefore resides in how $p_t$ is generated. The three variants below differ only there.

## 3.2 Slow state and gate

The slow state $s_t \in \mathbb{R}^{n}$ integrates a scalar reward signal $r_t$ over trials:

$$
s_t = (1-\lambda)\, s_{t-1} + \lambda\, \sigma\!\left(w_s \cdot r_t\right),
\qquad \lambda = 1/\tau_s ,
\tag{3}

$$

with $\sigma$ the logistic function and $w_s \in \mathbb{R}^{n}$ a per-channel weight. In the experiments reported here $w_s > 0$, so a correct trial drives $s$ up and a failed trial drives it down; the sign of $w_s$ decides which outcome opens the gate, and the two choices are mirror images, as we note in Section 4.3. The gate is a per-channel hysteresis on $s_t$ with thresholds $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$:

$$
p_{t,i} = 1 \ \text{if}\ s_{t,i} \ge \theta_{\mathrm{on},i},\quad
0 \ \text{if}\ s_{t,i} \le \theta_{\mathrm{off},i},\quad
p_{t-1,i}\ \text{otherwise}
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
p_{t+1} = 1 - p_t \ \text{if}\ c_t \ge K,\quad p_t \ \text{otherwise};
\qquad c_t \leftarrow 0 \ \text{on a flip}
\tag{6}

$$

where $e_t = 1$ for a failed trial (accuracy below 0.9) and $0$ for a good one, so that the counter rises by one on failure and falls by one on success, and $K$ is the threshold in trials. The threshold $K$ is the unit's only new hyperparameter, and Section 6 shows that it has a direct interpretation: it is the number of trials the unit spends recovering after a rule change.

Two forms of this counter appear in the paper and we name them, because the design equation depends on which is in play. Equation (5) is the batch-level form: a trial counts as failed when the batch accuracy is below $0.9$, and the counter moves by $\pm 1$, so the threshold $K$ is in trials. The example-level form, used in all of the main experiments, is

$$
c_t = \max\!\left(0,\; c_{t-1} + n_t - 64\,r_{\mathrm{ref}}\right),
\tag{5b}
$$

where $n_t$ is the number of wrong examples in the batch, $r_{\mathrm{ref}} \in (q_0, q)$ is the reference error rate, and the flip threshold is $64K$; here $K$ is in units of 64 errors. The unreferenced variant sets $r_{\mathrm{ref}} \to 0$ and subtracts only on a perfectly clean batch; it is simpler but keeps the null drift negative only for near-saturated classifiers, which is why the experiments use the referenced form with $r_{\mathrm{ref}} = 0.35$. Every experiment reported here uses Eq. (5b); the batch-level form is the simplification that results when a trial is counted as failed whenever any example in it is, and we give it only because the design equation reads more transparently in that limit. The two agree exactly when every trial of a misaligned block is wrong, which is why the saturated sweep cannot tell them apart.


## 3.4 Training

Two details are needed to train a discrete gate. Straight-through estimation [33]. The forward pass uses the hard gate (4); the backward pass uses a sigmoid surrogate centred between the two thresholds,

$$
\frac{\partial p}{\partial s} \;\approx\; \frac{1}{k}\,\sigma'\!\left(\frac{s - θ̄}{k}\right),
\qquad θ̄ = \tfrac{1}{2}(\theta_{\mathrm{on}} + \theta_{\mathrm{off}}),
\tag{7}

$$

with temperature $k = 0.05$. The surrogate makes $w_s$ and the thresholds trainable even when the gate is far from switching; it does not make the gate's *behavior* continuous, which is the point of the discrete formulation. Truncated backpropagation through time. The slow state is unrolled for 10 trials and the graph is detached at the window boundary. Windows are processed in order, so the state itself is carried across windows even though the gradient is not. All models use Adam [34] with learning rate $10^{-3}$, batch size 64, and gradient clipping at norm 1.0. A two-phase schedule (warm-up with $p\equiv 0$ and no rule switches, then adaptation with switches and the gate enabled) is used wherever the latch is active; it is defined and justified in Section 6.3.

## 3.5 Tasks

Three tasks are used, deliberately chosen so that the realizability condition of Section 7.1 is satisfied in one case and violated in the others. - **T1, static ten-class.** MNIST [35], 50,000 training and 10,000 validation images (a split of the official training set, since the distributed test set was unavailable to us). No rule changes. Used as an entry ticket: the unit must not degrade a task it has no business improving.
- T2, binary rule switching. Handwritten digits, classes 3 and 8, described below. The label is $y$ or $1-y$, switching every $B = 40$ batches. The two rules are exact inverses, so this is the favourable case of Section 7.1.
- T3, ten-class negative control. MNIST with a label permutation that no gain inversion can implement (Section 7.1). Used only to characterize what a firing gate does when it cannot express the required change. $B$ and $K$ are expressed in batches (of 64 examples) rather than in individual examples, because the reward is aggregated per batch in all reported runs unless stated otherwise. Section 6.7 reports the per-example variant and shows that the conclusions are unchanged.

## 3.6 Metrics

Accuracy is reported **per block**, i.e. the mean over the $B$ trials between two rule changes, because that is the interval in which the gate is meant to act. Section 4.2 explains why a global accuracy, or a "trials to recover" metric averaged over blocks, is misleading for an oscillating unit. Three health checks accompany every run, because a gate that does nothing produces clean-looking results: 1. **Trigger rate**: the fraction of trials with $p = 1$. A value at 0 or 1 means the mechanism was never exercised.
2. **Block flips**: the number of gate transitions per block. More than one means the state is not being held.
3. **$\alpha$ drift**: the learned value of $\alpha$. A gain that migrates towards 0 indicates that the optimizer is switching the mechanism off rather than using it. We adopted these checks after observing that the naive metrics can be satisfied by a unit in which the gate is inert (Section 4.2).

**Seeds.** Every number is a mean over seeds, and we state the count where the number appears. The main comparison uses ten seeds because it carries the paper's central claim and we wanted its confidence intervals to be tight. The mechanism checks and ablations — the $K$ sweep, the four datasets, the noise and granularity sweeps, the backbones, the scalar-feedback comparison — use three; the tuned baselines and the action/oracle comparison use five; the width sweep, the ten-class control and the long-horizon run use three to five. We did not seed every auxiliary experiment to ten because the effects there are large compared with the seed spread (most standard deviations are below $0.02$), and the smallest count in the paper is now three, which is the minimum at which a variance can be estimated.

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

**Figure 2.** The leaky gate cannot hold a decision. Top: per-batch accuracy on the binary rule-switching task, with vertical lines marking rule switches; the trace alternates between blocks at ceiling and blocks in which the gate chatters. Bottom: gate state $p$ and slow state $s$. Full specification; mean of three seeds, shading in the top panel is the standard deviation.

Figure 2 shows the result. The per-block accuracy does not settle; it alternates between $\approx 1.0$ and $\approx 0.5$. The overall accuracy is $0.585$ over three seeds, compared with $0.563$ for the same network without a gate and $0.899$ for the latched unit of Section 6 (ten seeds). The oscillation is not noise: it is present in every seed, and the block means differ by less than $0.01$ across seeds at each phase. Two details of the data are worth recording. The period is exactly two blocks. The gate is not merely noisy; it is *phase-locked* to the rule schedule with a lag of one block. In the locked blocks the gate happens to be in the state the current rule requires, and accuracy is at ceiling; in the alternating blocks it is in the state the *previous* rule required, and accuracy is at the level of a systematically wrong classifier. The lower panel of Figure 2 shows the mechanism directly: the slow state $s$ is driven up during the correct blocks and down during the incorrect ones, and $p$ follows it with a delay. The naive recovery metric is meaningless here. If one measures "trials to regain 90% accuracy after a switch", the oscillating unit scores 6.3 — better than the no-gate baseline's 35. That number is an artefact: a block that happens to be in phase reaches 90% within a few trials, and the metric averages over both phases. Any evaluation of a stateful gate must therefore report per-block accuracy, or first verify that the state is being held. We used the latter as a health check throughout.

## 4.3 Why the leaky state has no attracting state

The mechanism is visible in Eq. (3). The slow state is a first-order filter driven by the reward:

$$
s_t = (1-\lambda) s_{t-1} + \lambda\,\sigma(w_s r_t),
\qquad s^\ast = \sigma(w_s r_t).
\tag{9}

$$

With $\sigma(\cdot) \in (0,1)$ and $w_s > 0$, a correct trial drives $s_t$ towards $\sigma(w_s) \approx 0.88$ and an incorrect one towards $\sigma(-w_s) \approx 0.12$. Equation (4) opens the gate at $s \ge \theta_{\mathrm{on}}$, so in this parameterisation **success opens the gate**.

The closed loop then runs as follows. The gate is open; on the task this makes the prediction wrong, because the inversion is only correct for one of the two rules. Wrong trials drive $s$ down towards $0.12$; when $s$ crosses $\theta_{\mathrm{off}}$ the gate closes. Closed, the prediction is right; right trials drive $s$ up towards $0.88$; when $s$ crosses $\theta_{\mathrm{on}}$ the gate opens again. Neither state is attracting: each one generates the signal that undoes it. The loop is self-defeating in the mirrored sense — not "the gate's success removes the evidence that opened it", but "the gate's action destroys the success that opened it".

That description is not a story we inferred from the aggregate accuracy; it is measured. Over the adaptation phase the correlation between the slow state and the trial accuracy is $+0.995$, and the correlation between the fraction of open channels and the trial accuracy is $-0.315$: the state tracks performance almost perfectly, while the gate is open *most* when the model is doing *worst*, because an open gate is what makes it do badly (open fraction $0.68$ on high-accuracy trials, $1.00$ on low-accuracy ones). Flipping the sign of $w_s$ exchanges the two roles — correlation $-0.997$ for the state and $+0.316$ for the gate — and the oscillation is unchanged. Which of the two outcomes opens the gate is a convention; the self-defeat is not.

This is the precise sense in which the leaky unit fails. It is not that the dynamics are unstable in the numerical sense — they are bounded and reproducible. It is that the leaky formulation makes the gate's own success into its reset signal.

## 4.4 Why the period is two blocks, not something else

If the gate merely reset itself, one would expect a fast oscillation with a period set by $\tau_s$. What we observe instead is a slow one, phase-locked to the task. The reason is that the gate's correction arrives one block late, and a one-block lag is self-sustaining. Suppose the gate is in the wrong state at the start of a block. The model is then systematically wrong for that block, the slow state (here a leaky integrator) accumulates evidence, and the gate flips. But by the time the flip has occurred and the fast pathway has re-equilibrated, the rule has flipped again. The gate is now correct for the *previous* rule, which is the wrong state for the current one. The same sequence repeats, always one block behind. This is the standard signature of delayed feedback [37]: the loop locks to the driving frequency with a fixed phase lag, and the lag is stable because each correction is triggered by the preceding block's errors. The lag is set by how long the leaky integrator takes to cross its threshold, of order $\tau_s \ln$ of the distance to the fixed point. That is why the oscillation is only clean when $\tau_s$ is small compared with $B$: at $\tau_s = 2$ and $5$ the pattern becomes irregular, and at $\tau_s = 20$ the gate is too slow to track at all.

## 4.5 Ruling out the alternatives

Three explanations other than the leaky dynamics are available, and we tested each. Is the base task simply too hard? No. The same network, trained on the same data with a *static* rule (no switches), reaches $0.992$ within one epoch. The representational capacity is sufficient; what fails is the switching. Is the oscillation an optimization artefact? No. It is present in every seed we ran, on both synthetic prototypes and handwritten digits, and with both per-block and per-trial reward granularity. It therefore belongs to the closed loop rather than to a particular run or initialization. Is it specific to our simplified implementation? No — it is worse under the full specification. With learnable per-channel thresholds, a learnable $w_s$, and per-trial rewards, the same task yields $0.552$ with per-block rewards and $0.568$ with per-trial rewards, as reported in Section 6.7. Making the gate more expressive makes the oscillation more regular, not less.

## 4.6 Summary of the section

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
Three regimes are visible. - **$T \le 20$: collapse.** Accuracy sits at $0.18$–$0.37$, above the $0.10$ prior but far below the $0.93$ obtained with a fixed mask; the upper end is the $T=1$ point, discussed in Section 7.3. The network does not learn a degraded solution; it fails to learn.
- $40 \le T \le 160$: recovery, incomplete. Accuracy climbs monotonically but has not reached the fixed-mask level even at $T = 160$, where it is $0.79$ against $0.93$.
- **$T = \infty$: absorption.** The gate has no effect at all, as established in Section 7.2.

## 5.3 Why: the readout cannot track a moving target

The mechanism is that the gate changes the function that the readout has to fit. If we denote by $f_T$ the function computed with mask $p^{(k)}$, the readout is being asked to minimize

$$
\sum_k \sum_{t \in [kT,(k+1)T)} \mathcal{L}\big(f_T(x_t;\theta), y_t\big)
\tag{11}

$$

with a single set of weights $\theta$. When $T$ is small compared with the time the optimizer needs to re-fit, the sum in (11) has no common minimum: successive terms pull the readout in incompatible directions, and the result is a compromise that fits none of them. This is the same obstruction as learning under a non-stationary label distribution, but generated internally by the gate rather than by the data. To quantify the timescale, we measured the recovery profile directly. Figure 3(b) plots accuracy as a function of the number of batches elapsed since a mask change, averaged over all changes in an epoch, for $T = 80$ and $T = 160$.

**Table 3.** Recovery of accuracy after a gate change, averaged over all changes in an epoch (three seeds, 20,000 training images, gate update period $T=160$ and $T=80$).
| Batches since change | 0–9 | 10–19 | 20–29 | 30–39 | 40–49 |
|---|---|---|---|---|---|
| $T=160$ | 0.21 | 0.47 | 0.71 | 0.82 | 0.89 |
| $T=80$ | 0.15 | 0.29 | 0.48 | 0.69 | 0.85 |

Accuracy starts at $0.21$ in the first ten batches after a change, against a chance level of $0.1$, and approaches its steady state over roughly **40 batches**. We denote this recovery time $\tau_{\mathrm{adapt}}$. The phase curve is then read directly: the transition from collapse to partial recovery occurs where $T$ becomes comparable to $\tau_{\mathrm{adapt}}$.

At $T = 20 \approx \tau_{\mathrm{adapt}}/2$ the gate changes before the readout has recovered; at $T = 160 \approx 4\,\tau_{\mathrm{adapt}}$ there is time to re-fit, and accuracy is high — though still short of the fixed-mask baseline, because every change destroys part of what the previous interval built.

## 5.4 The criterion, and its practical form

The results above condense into a requirement whose scope we state explicitly: > **(C2)** When the gate's change is *not* a correction of the current error — a random re-draw of the mask, for instance — its update period must be much larger than the readout's adaptation time, $T \gg \tau_{\mathrm{adapt}}$. The qualifier is essential and we did not appreciate it at first. A corrective change costs nothing to absorb: an oracle that flips the sign every $B = 40$ batches, i.e. as fast as $\tau_{\mathrm{adapt}}$, reaches $0.956$ (Section 6.5.3). Only a change the readout cannot absorb — one that replaces the function it has learned — has to be slow. Failure II is therefore about *non-corrective* gate changes, and (C2) applies to them. Two remarks on how to use (C2). First, it is a *ratio*, not a constant. In our experiments $\tau_{\mathrm{adapt}}$ was 30–40 batches, but it is a property of the learner (learning rate, architecture, batch size), not of the task. A designer should measure it once (by perturbing the gate and watching the accuracy recover) and then set the update period from it. The measurement costs one short run and converts (C2) from a slogan into a number. Second, even a generous $T$ leaves a residual cost. The fixed-mask ceiling of $0.93$ was not reached at $T = 160$; it was approached. A gate that changes $m$ times during training pays roughly $m \cdot \tau_{\mathrm{adapt}}$ batches of degraded accuracy. This is the quantitative form of the old advice that memory should be updated rarely: the cost of an update is not the update itself but the re-learning that follows it.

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

## 5.7 Summary of the section

A gate that changes on the timescale of learning makes the target non-stationary and prevents training: accuracy falls to $0.18$–$0.22$.
- The relevant timescale is the readout's adaptation time, measured here at 30–40 batches; the transition occurs when the gate's update period approaches it.
- Even a gate that changes rarely pays a residual cost, because each change forces re-learning.
- The anomaly at $T=1$ is a change of regime, not noise.

---

# 6. A latch that holds: from leaky integration to integrate-and-fire

Sections 4 and 5 showed that the natural formulation of the HSG fails in two distinct ways: a leaky slow state resets itself once performance recovers, and a gate that updates on the timescale of learning destabilizes the readout. Both failures share a single cause — the gate has no mechanism that makes its state *persist* across the interval in which it is needed. In this section we replace leaky integration with an integrate-and-fire counter, optionally precede it with a short warm-up, and show that the resulting unit holds its state and obeys an design equation.

## 6.0 A reduced model, and what remains open

The two failures are usually analysed as if the state and the gate were a closed system. They are not, and saying so is the reason we do not offer an analytic boundary for the phase curve of Section 5.2. The reward that drives $s_t$ is produced by the same network the gate controls, so the loop has a third variable: the readout's accumulated compensation, which we call $c_t$ in what follows. Once the gate flips, the readout begins to learn around the new state, and that learning changes the error rate that the slow state integrates. Any analysis that holds the readout fixed is therefore analysing a system that does not exist.

We built the smallest model that keeps all three variables. The slow state follows Eq. (3). The gate follows the hysteresis of Eq. (4). The accuracy of a trial is a sigmoid of the match between gate and rule plus $c_t$. And $c_t$ relaxes towards the mismatch with time constant $\tau$, which is how the readout's absorption of a stationary gate enters the loop. With four free parameters ($w_s$, the two thresholds, and $\tau$), the model reproduces the qualitative structure we observe: under a fixed rule it settles and shows no block-level alternation (standard deviation across blocks 0.01), while under switching it produces the block-level alternation (standard deviation 0.30). It does not reproduce the measured curves quantitatively, and we do not claim that it does: fitting $\tau$ and the thresholds would require a study of its own, and the boundary of Section 5.2 is reported as a measurement rather than as a prediction.

The model reproduces the two aggregate numbers — $0.95$ against the measured $0.997$ under a fixed rule, $0.78$ against $0.585$ under switching — but it fails a test we set it, and the failure is the reason we do not present it as a theory. The model predicts that the oscillation should be favoured by a narrow hysteresis band. We measured it directly by fixing the thresholds and varying the band: the wide band $(0.65, 0.35)$ gives $0.585 \pm 0.145$ and the narrow one $(0.80, 0.60)$ gives $0.633 \pm 0.014$ (three seeds each). The means differ by $0.048$, which is small compared with the spread of the wide band, so we cannot claim a systematic effect of width in either direction. What the run does show is a difference in *reliability*: the wide band ranges from $0.453$ to $0.740$ across seeds while the narrow one stays within $0.025$, so a narrow band is the safer choice even though it is not systematically more accurate. What does move the measurement is the level of the thresholds rather than their separation, because a high threshold keeps the gate closed and the error rate high. Our model has no such dependence, since its accuracy function is symmetric in the two states. A later version, which separates two things the first one conflated — the readout *absorbing the gate's inversion*, which is a reparameterisation and can be fast, and the readout *learning the rule*, which cannot — does reproduce the gate statistics: with the wide band the gate is open $0.74$ of the time against a measured $0.75$, and with the narrow band $0.00$ against $0.06$. It still gets the accuracy ordering wrong, and we take this to mean that the missing ingredient is the readout's adaptation time, which we have not calibrated. We report the model, the agreements and the disagreements, and we do not claim it as validated.

What we can state without a fitted model is why the naive argument fails. If the readout is held fixed, the analysis predicts that a slow enough gate will never oscillate, because its state cannot cross a threshold within a block. That prediction is wrong, and the measurements say so at every $\lambda$ we tried, including the slowest. The reason is the compensation term: a gate that is slow enough to hold also gives the readout time to absorb it, and an absorbed gate stops generating the errors that would close it. Slowness and self-defeat are not independent axes; they trade against each other through $c_t$. We state this as the open problem it is, rather than as a result.

## 6.1 Why leaky integration cannot hold

Let $s_t \in [0,1]^n$ be the slow state and $p_t \in \{0,1\}^n$ the gate, with

$$
s_t = (1-\lambda)\, s_{t-1} + \lambda\, \sigma\!\left(w_s \cdot r_t\right),
\qquad \lambda = 1/\tau_s ,
\tag{12}

$$

where $r_t \in \{-1,+1\}$ is the trial-level reward and $\sigma$ is the logistic function. The gate is a per-channel hysteresis on $s_t$ with thresholds $\theta_{\mathrm{on}} > \theta_{\mathrm{off}}$. Equation (12) has a fixed point at $s^\ast = \sigma(w_s r_t)$. Because $r_t$ is positive whenever the model is correct, $s_t$ is driven *back* towards $s^\ast$ as soon as the error that opened the gate disappears. With a symmetric reward the gate therefore has no attracting state: it opens on errors and closes on recovery, and the closed loop settles into a period-2 orbit in which the gate is correct on one block and wrong on the next. Figure 2 shows the orbit for the full specification (learnable per-channel thresholds, learnable $w_s$, per-trial rewards); the per-block mean accuracy alternates between $\approx 1.0$ and $\approx 0.5$, and within the failing blocks the gate flips several times per block. The point is not that the dynamics are noisy — they are deterministic and reproducible across seeds. The point is that the leaky state contains no memory of the decision it just made. Once performance recovers, the signal that produced the decision has moved back across the threshold that produced it.

## 6.2 The latch

We replace (12) with an integrate-and-fire counter. Let $e_t = 1$ for a failed trial and $0$ otherwise, and $c_t$ a non-negative counter,

$$
c_t = \max\!\left(0,\; c_{t-1} + 2e_t - 1\right),
\tag{13}

$$

$$
p_{t+1} = 1 - p_t \ \text{if}\ c_t \ge K,\quad p_t \ \text{otherwise};\qquad c_t \leftarrow 0 \ \text{on a flip.}
\tag{14}

$$

Three properties distinguish (13)–(14) from (12). (i) The state is an accumulator, not a filter. Errors add; they are not weighted against a decaying trace. A single recovered block does not cancel a decision. (ii) The transition is discrete and rare. The gate changes only when $K$ errors have accumulated. Between transitions $p_t$ is constant, so the function computed by the network is piecewise stationary — the condition identified in Section 5 as necessary for stable learning. (iii) The reset is explicit. After a flip the counter returns to zero, so the next transition requires a fresh burst of $K$ errors. This is a refractory period: the gate cannot chatter. The latch is the discrete analogue of the plateau potential that motivated the unit in Section 1 — a thresholded, self-holding state that is released by an explicit signal rather than by decay. Unlike the leaky formulation, it does not claim to reproduce the subthreshold dynamics of a dendrite; it reproduces the *decision* those dynamics implement.

The update is not ad hoc. With the error count as the monitored quantity, $c \leftarrow \max(0, c + 2e - 1)$ is a cumulative-sum (CUSUM) scheme with reference value one half in this simplified form, and decision threshold $K$: the construction Page [38] introduced for detecting a change in the mean of an observed sequence, and which Lorden [39] showed to minimise the worst-case expected detection delay subject to a bound on false alarms. In that language the design equation of Section 6.4 is an average-run-length statement, $T_{\mathrm{rec}} = K/(q-r_{\mathrm{ref}})$ being the expected delay when the error rate has moved to $q$. Two differences from the classical setting are worth stating. The monitored sequence is not exogenous: the error rate is produced by the network the gate controls, so detector and system sit in a closed loop and the standard ARL formulas do not carry over unchanged. And $K$ is chosen against a latency budget rather than a false-alarm rate, because the failure we care about is a late flip rather than a spurious one.

That choice can be made quantitative. In the CUSUM the two relevant times have different dependence on the threshold: the detection delay is linear in $K$ — the design equation of Section 6.4 gives $T_{\mathrm{rec}} \approx K/(q - r_{\mathrm{ref}})$ — while the expected time to a false alarm grows much faster — exponentially in $K$ once the null error rate is well below one half, which is the classical result that makes the scheme useful over a wide range of thresholds. The two behaviours make the choice easy in this setting. The claim depends on the null error rate $q_0$, which we now state. When no rule change has occurred and the gate is in the correct state, the trial error rate in our runs is $q_0 \approx 0.01$–$0.05$. Only for $q_0 < 1/2$ is the false-alarm time exponential; at $q_0 = 1/2$ the counter is a reflected random walk with zero drift and the expected hitting time is exactly $K(K+1)$, which is $30$ batches at $K = 5$ and therefore *shorter* than a block. The exponential argument is thus an argument about a well-below-chance error rate, not a general property of the counter, and it is the small $q_0$ measured here that puts us in that regime. What does constrain it is the accounting of Section 6.4: recovery must leave the majority of the block correct, which is the condition $K < qB/2$. In this respect the gate is a detector whose operating point is set by how much of the block one is willing to spend recovering, not by a false-alarm requirement — an unusual regime for a CUSUM, and the reason the design equation looks simpler here than in its usual applications.

## 6.3 Warming up the readout

Table 5 reports the ablation of the two ingredients. The latch works without a warm-up ($0.786$) and improves modestly with one ($0.805$, a gain of $0.019$ over three seeds); the leaky gate fails in both cases ($0.625$ without and $0.568$ with). A two-phase schedule is therefore adopted as a default, not a requirement: - **Phase 1 (warm-up).** Train with $p \equiv 0$ and no rule switches, so that the readout learns the base mapping while the gate is inert.
- **Phase 2 (adaptation).** Enable rule switches and the latch.

**Table 5.** Ablation of the two ingredients of the fix (binary rule switching, $B=40$, $K=B/8$, three seeds).
| Gate | Warm-up | Accuracy |
|---|---|---|
| Leaky | no | 0.625 |
| Leaky | yes | 0.568 |
| Latch | no | 0.786 |
| Latch | yes | 0.805 |

Two things are worth noting. First, the warm-up is not what makes the latch work: without it the counter still accumulates from a random initialization and reaches $0.786$, because its flip is restorative rather than random. Second, the warm-up does not help the leaky gate, and in this run it slightly hurts it ($0.625$ without against $0.568$ with), which is consistent with the analysis of Section 4: the leaky state fails not because it starts in the wrong place but because it cannot hold, and a better starting point simply gives it further to fall.

We kept the warm-up because it costs one epoch and removes a source of variance when the counter threshold is small, but the results do not depend on it.

## 6.4 A design equation

Under the following assumption the behavior of the latched unit is exactly predictable. > **(A1)** The logits required by the two rules are negatives of one another up to an additive constant, $z^{(B)} = -z^{(A)} + c$, and the gate is a global gain inversion with $\alpha = -2$. By Lemma 1 (Section 7.1) this makes the rule change a genuine involution of the predicted labels, which is possible exactly when the task is binary. Under (A1), every trial in a block following a switch is misclassified until the gate flips. Hence $e_t = 1$ for all $t$ in the block, the counter increases by one per trial, and the flip occurs at trial $K$. The inversion then restores the correct mapping exactly, so the remaining $B-K$ trials are correct. > **Proposition 1.** Under (A1), the recovery time after a rule switch and the block accuracy of the latched unit are
>

$$
T_{\mathrm{rec}} = K, \qquad \mathrm{Acc} = 1 - \frac{K}{B}, \tag{15}

$$

> where $B$ is the block length in trials. Equation (15) is a *design* equation rather than a discovery: the recovery time is, by construction, the number of errors the counter must accumulate. What is not definitional is that this latency is the only cost.

With a reference rate the same accounting gives the general form, which we use from Section 6.6 onwards: $T_{\mathrm{rec}} \approx K/(q - r_{\mathrm{ref}})$ and $\mathrm{Acc} = (1-q_0) - (q-q_0)T_{\mathrm{rec}}/B$, where $q_0$ is the aligned error rate and $q$ the misaligned one. Equation (15) is its saturated special case. Section 8.1 derives the general form and states the null-drift condition that goes with it.

The oracle comparison in Section 6.8 shows that once the gate fires, the unit behaves as though the change had been announced, so $K$ is a *detection* budget and not an approximation to one. Its content lies in the assumption. (A1) is not automatically satisfied: it fails whenever the new rule is not a sign inversion, and (as Lemma 1 makes precise) a sign inversion is a genuine rule change only for binary tasks. The leaky unit of Section 6.1 satisfies none of it. What (15) buys is a predictable trade-off: the designer chooses a recovery budget $K$ and reads off the steady-state accuracy.

## 6.5 Verification

We swept $K \in \{2,3,5,8,10,16,20\}$ with $B = 40$ over three seeds, using the binary rule-switching task of Section 4, with the counter of Eq. (5b) and $r_{\mathrm{ref}} = 0.35$.

![Figure 4](out/k_law5.png)

**Figure 4.** Left: measured recovery time against $K$ (points) and the first-order prediction $K/(\hat q - r_{\mathrm{ref}})$ (dashed), with $\hat q$ measured in the same runs. Right: block accuracy, measured, against the first-order expression $(1-q_0) - (\hat q-q_0)T_{\mathrm{rec}}/B$, with $\hat q$ the same measured error rate. Three seeds, $B = 40$, $r_{\mathrm{ref}} = 0.35$. The dashed lines are not fitted; the quantities taken from the data are $\hat q$ (left) and $\hat q$ together with $q_0$ (right).

**Table 6.** Recovery time and block accuracy against $K$, three seeds, $B = 40$, $r_{\mathrm{ref}} = 0.35$.
| $K$ | $\hat q$ | $T_{\mathrm{rec}}$ (measured) | $K/(\hat q - r_{\mathrm{ref}})$ | Acc (measured) |
|---|---|---|---|---|
| 2 | 0.97 | 2.7 | 3.2 | 0.899 |
| 3 | 0.97 | 3.4 | 4.8 | 0.877 |
| 5 | 0.97 | 6.3 | 8.0 | 0.805 |
| 8 | 0.96 | 17.4 | 13.1 | 0.659 |
| 10 | 0.94 | 17.1 | 16.9 | 0.681 |
| 16 | 0.94 | 19.6 | 27.0 | 0.561 |
| 20 | 0.89 | 25.1 | 37.2 | 0.556 |

Two features of the table are worth stating plainly. First, the prediction is close where the recovery is short compared with the block: at $K = 2, 3, 5$ the measured values are $2.7$, $3.4$ and $6.3$ against predicted $3.2$, $4.8$ and $8.0$, and the measured accuracy follows the first-order expression derived in Section 6.4. Second, it is not close once recovery approaches the block: at $K = 16$ and $20$ the prediction exceeds the measurement ($27.0$ against $19.6$, and $37.2$ against $25.1$), because a block of $40$ batches censors a recovery that would have arrived after it ended. The sweep is also not monotone at $K = 8$ — recovery is longer there than at $K = 10$ — which is within the seed-to-seed spread of this regime and which we report rather than smooth over. We therefore present the design equation as a first-order account of the detector, accurate in the regime where the gate is meant to be used, and we do not claim it holds as recovery approaches the block length.

### 6.5.1 The law scales with the block length

Equation (15) predicts not only the $K$-dependence at fixed $B$ but the $B$-dependence at fixed ratio $K/B$. We repeated the sweep at $B=20$, $40$ and $80$ with $K/B = 1/8$ and $1/4$ (three seeds).

**Table 7.** The law across block lengths.
| $B$ | $K$ | $K/B$ | Accuracy (measured) | Gate flips | No gate |
|---|---|---|---|---|---|
| *gate active* | | | | | |
| 20 | 2 | 0.125 | 0.800 | 7 | 0.486 |
| 20 | 5 | 0.250 | 0.586 | 7 | 0.486 |
| 40 | 5 | 0.125 | 0.805 | 3 | 0.539 |
| 40 | 10 | 0.250 | 0.681 | 2 | 0.539 |
| *readout self-heals* | | | | | |
| 80 | 10 | 0.125 | 0.832 | **0** | 0.832 |
| 80 | 20 | 0.250 | 0.832 | **0** | 0.832 |

At $B = 20$ and $40$ the ratio does most of the work: at a fixed ratio the two lengths agree to within $0.005$ at $K/B = 1/8$. The $B = 80$ rows are different in kind and we report them as such. There the gate never fires — the flip count is exactly zero in every seed — because the readout has enough batches inside each block to re-fit the inverted rule on its own. Its accuracy is therefore identical to the ungated network ($0.832$), and identical for $K = 10$ and $K = 20$, since the threshold is never reached in either case. This is the same regime as Section 6.10: when the change is absorbable within the block, there is nothing for the detector to detect. The law of Table 7 therefore describes the regime in which the gate is actually used, and the $B = 80$ rows mark where that regime ends.

![Figure 5](out/fig7_traces.png)

**Figure 5.** Accuracy as a function of the trial index within a block, for $K=5$ and $K=20$ ($B=40$, three seeds). The $K=5$ unit has recovered by the eighth trial; the $K=20$ unit is still climbing when the block ends, which is the breakdown discussed in Section 6.6. Within the range where the gate engages, accuracy tracks the ratio $K/B$ rather than the absolute block length: Table 7 gives $0.800$ and $0.805$ at $K/B = 0.125$ and $0.586$ and $0.681$ at $K/B = 0.250$. The measured values sit below the first-order prediction for the reason given in Section 6.6, namely that a block of finite length censors the recoveries that would have arrived after it ended.

### 6.5.2 Four datasets

To check that the effect is not a property of one dataset, we repeated the experiment on four binary tasks from three modalities: two class pairs from the 8x8 digit images of the scikit-learn `digits` set (3 vs 8, and 0 vs 1; 360 and 361 source images respectively), a tabular medical dataset (breast cancer, 30 features) and a chemical one (wine, 13 features). These are deliberately small datasets, and each was split 70/30 by stratification before any augmentation, so no source image appears in both the warm-up and the adaptation stream; both halves were then resampled with Gaussian noise to 40,000 examples. They are *not* the 28x28 MNIST images used in Sections 6.8 and 9, and the accuracies in Table 8A are correspondingly a little higher. Table 8 reports the result together with three further controls. The latched unit improves on the no-gate baseline on all four: $0.482 \to 0.902$ and $0.478 \to 0.904$ on the two digit tasks, $0.563 \to 0.751$ on breast cancer and $0.528 \to 0.788$ on wine. The absolute gain is smaller on the two tabular sets, and the reason is headroom rather than a weaker effect: measured against a perfect classifier, the gate closes $81%$ and $82%$ of the remaining gap on the digit tasks and $43%$ and $55%$ on breast cancer and wine. The direction of the effect is universal across the four; its magnitude is set by how much room the ungated model leaves. Two datasets are in play and it is worth keeping them apart. Panel A of Table 8 uses the 8x8 scikit-learn images described above, resampled with noise after a stratified split. Every other number in Sections 6.6 onwards comes from the real, un-augmented MNIST training subset (9,943 images for 3 vs 8 and 10,610 for 0 vs 1), so none of those results depends on synthetic augmentation. The augmented variants of Sections 4 and 5 are the deliberately saturated setting used there, not the setting of these comparisons.

### 6.5.3 Robustness and an oracle decomposition

Across hidden widths of 32, 64, 128, 256 and 512 the latched unit stays between $0.893$ and $0.905$ (three seeds each), while the ungated baseline rises with capacity from $0.536$ at 128 units to $0.666$ at 512. Two things follow. The latched accuracy is pinned by the block budget $K/B$, which does not depend on width, and it barely moves across a 16-fold change in capacity; the ungated baseline, by contrast, is capacity-limited and improves steadily. The margin therefore narrows with width, from $0.36$ at 128 units to $0.24$ at 512, because the baseline catches up rather than because the latch degrades. 
**Table 8.** Additional controls. (A) Four binary datasets. *Gap closed (to ideal 1.0)* is $(\mathrm{Acc}_{\rm latch}-\mathrm{Acc}_{\rm base})/(1.0-\mathrm{Acc}_{\rm base})$, computed against an ideal ceiling of 1.0 rather than against a measured oracle. It is a dataset-agnostic upper bound on how much of the gap remains reachable, and therefore a conservative lower bound on the fraction of the oracle gap that the latch closes. (B) Robustness to hidden width. (C) Oracle decomposition on digits. (D) Alternative backbones. Width scaling is reported in Supplementary Table S1.
| Panel | Configuration | Accuracy |
|---|---|---|
| A | sklearn digits 3v8, no gate / latch / gap closed to 1.0 | 0.482 / 0.902 / 81% |
| A | sklearn digits 0v1, no gate / latch / gap closed to 1.0 | 0.478 / 0.904 / 82% |
| A | breast cancer, no gate / latch / gap closed to 1.0 | 0.563 / 0.751 / 43% |
| A | wine, no gate / latch / gap closed to 1.0 | 0.528 / 0.788 / 55% |
| B | width 32 / 64 / 128 (three seeds) | 0.893 / 0.896 / 0.899 |
| C | digits 3v8, latch / oracle | 0.899 / 0.956 |
| D | CNN backbone (8x8 digits), no gate / latch | 0.506 / 0.903 |
| D | attention backbone (8x8 digits), no gate / latch | 0.574 / 0.888 |

### 6.5.4 Robustness to noise and to non-periodic switching

Three further checks address conditions under which the counter might be expected to fail. **Counter design.** Table 9 compares the two counters of Section 3.3 at zero reward noise. The unreferenced counter, which subtracts only when a batch is perfectly clean, reaches $0.884$; the reference CUSUM with $r_{\mathrm{ref}} = 0.35$ reaches $0.899$. The difference is small and the reason is that on this task the aligned error rate ($q_0 \approx 0.03$) is far below the reference, so neither counter fires spuriously. The choice matters on harder tasks, where only the referenced form keeps the null drift negative (Section 6.2). **Noisy feedback.** Real supervision is noisy: some errors are missed and some successes are reported as failures. We flipped a fraction $\varepsilon$ of the binary trial rewards and swept $\varepsilon \in \{0, 0.1, 0.3\}$. This is not a zero-mean perturbation, and being explicit about why matters because the mechanism is easy to misstate: flipping a fraction $\varepsilon$ of a binary signal moves its error rate from $q_0$ to $q_0 + \varepsilon(1 - 2q_0)$, so at $q_0 \approx 0.03$ and $\varepsilon = 0.3$ the counter sees an error rate near $0.31$. The latch degrades from $0.899$ to $0.846$, which is a real degradation rather than a flat response. What keeps it working is that $0.31$ remains *below* the reference $r_{\mathrm{ref}} = 0.35$, so the null drift stays negative and the counter does not fire on its own. Pushing further confirms the reading: at $\varepsilon = 0.45$ the mean error rate reaches $0.485$, crosses the reference, and spurious flips appear — $10.4$, $4.0$ and $1.8$ per epoch at $K = 2, 5, 10$. The advantage over a leaky state is therefore not that a counter ignores variance. It is that the counter is governed by the sign of the drift, which a shift can be checked against analytically, whereas a leaky fixed point moves continuously with the mean and has no such threshold.

**Non-periodic switching.** All experiments so far switch the rule at fixed intervals, and a reviewer may reasonably ask whether the mechanism depends on that regularity. We repeated the binary task with block lengths drawn uniformly from 20 to 60 batches. The latched unit reaches $0.891$ against $0.584$ for the network without a gate, so the mechanism does not require a known period — it only requires that the switches be rarer than its own update timescale. **Long horizon.** Finally, we ran the adaptation phase for ten epochs, i.e. about 234 rule switches. Per-epoch accuracy moves between $0.854$ and $0.916$ (five seeds), with a first-to-last drift of $+0.039$. The shape is initial adaptation followed by consolidation: the first epochs are still transient, with the counter warming up and the readout re-aligning at each switch, so accuracy climbs from $0.854$ to $0.915$; it then settles at $0.893$ and holds there for the remaining epochs. What the run rules out is degradation, not movement: there is no sign of catastrophic forgetting or of accumulated drift over 234 switches.

**Table 9.** Robustness checks. (A) Counter variants, $\varepsilon=0$. (B) Non-periodic switching, block length $U\{20,\ldots,60\}$; the slightly lower accuracy than in Table 8 reflects the shorter dwell windows, some as short as 20 batches. (C) Long-horizon stability, five seeds.
| Panel | Configuration | Accuracy |
|---|---|---|
| A | reference CUSUM, $r_{\mathrm{ref}}=0.35$, $K=2$ (used in this paper) | 0.899 |
| A | reference CUSUM, $K=5$ | 0.805 |
| A | unreferenced counter ($r_{\mathrm{ref}}\to 0$) | 0.884 |
| B | latch, random block lengths $U\{20,\ldots,60\}$ | 0.891 |
| B | no gate, random block lengths $U\{20,\ldots,60\}$ | 0.584 |
| C | long horizon, 10 epochs (234 switches) | 0.854–0.916 |

![Figure 6](out/fig9_noise.png)

**Figure 6.** Accuracy against reward noise for the latched gate (three seeds). Accuracy falls from $0.899$ with clean rewards to $0.846$ when 30% of trial rewards are flipped, a change of $0.053$; the gate degrades gracefully rather than failing.

### 6.5.5 Backbone generalization

Every experiment so far uses a single hidden layer. Three backbones converge on almost the same accuracy ($0.903$ for the convolutional one and $0.888$ for the attention one, against $0.899$ for the MLP) because the task itself saturates there: on 8x8 digit images the two classes are nearly separable, so all three reach the ceiling of what this data supports, and the coincidence of the numbers reflects that ceiling rather than an insensitivity of the measurement. We repeated the binary task with two other backbones: a small convolutional network (two convolution–pool blocks feeding a 64-unit layer) and a single self-attention block over eight feature tokens ($d=32$, four heads, mean-pooled). Both feed the same gated layer, and both are trained with the same protocol. Panel D of Table 8 reports the result: $0.506 \to 0.903$ for the convolutional backbone and $0.574 \to 0.888$ for the attention backbone, both against chance without the gate. The mechanism is therefore not specific to the multilayer perceptron used in the rest of the paper.

## 6.6 Where the equation stops working

At $K = 20 = B/2$ the first-order account and the measurement part company: the predicted recovery is $37.2$ batches, nearly the whole block of $40$, while the measured recovery is $25.1$, because the block ends before the counter would have fired. The accuracy ($0.556$) is therefore higher than the truncated prediction would suggest. The failure is in the recovery time, not in the accuracy, and the two diverge as $K$ approaches $B/2$. The reason is structural. The counter needs $K$ trials to accumulate, and the block must still contain enough correct trials for the flip to be *observed* as an improvement. When $K$ approaches $B/2$ the two requirements collide, and beyond $K = B/2$ the gate cannot complete a decision within a block at all. We therefore state the validity condition of the design equation explicitly:

$$
K < (q-r_{\mathrm{ref}})B/2. \tag{16}

$$

Equation (16) is not an empirical fit either; it follows from the same accounting as Proposition 1, and it is the practical constraint a designer faces when choosing a recovery budget.

## 6.7 Robustness to the full specification

The results above were obtained with the full specification of the unit: learnable per-channel thresholds $\theta_{\mathrm{on}}, \theta_{\mathrm{off}}$ with a soft ordering constraint, a learnable slow weight $w_s$, and per-trial rewards. Table 10 compares four variants.

**Table 10.** Robustness to the full specification (three seeds).
| Gate | Reward granularity | Accuracy |
|---|---|---|
| Leaky | per block | 0.552 |
| Leaky | per trial | 0.568 |
| Latch | per block | 0.539 |
| Latch | per trial | 0.805 |

Two observations are worth recording. First, the latch is *not* insensitive to reward granularity, and the direction is worth stating: with one bit per block it collapses to $0.539$, indistinguishable from the ungated baseline, whereas with a per-trial signal it reaches $0.805$. The counter needs enough observations to cross its threshold inside a block; a single bit per block delivers one observation per forty batches, which is too few at $K = 5$. The leaky gate is flat across the two settings ($0.552$ and $0.568$) because it fails for a different reason, which is consistent with Section 4. Learnable per-channel thresholds make the leaky gate change *faster*, which moves it further into the unstable regime of Section 5; the failure is therefore not an artefact of our simplification but is amplified by the full specification.

Second, the small difference between the $0.805$ measured here and the value predicted by Eq. (15) at $K = 5$ comes from the sample-level counter, which fires a fraction of a batch later than the block-level counter assumed in Proposition 1.

## 6.8 Comparison with gated baselines

Figure 7 shows the loss during adaptation for the three conditions. Only the latched unit goes below the chance level; a gate that is present but not held leaves the loss at $\ln 2$.

![Figure 7](out/fig4_loss.png)

**Figure 7.** Training loss during the adaptation phase for a plain MLP, the leaky gate and the latched gate. Only the latched gate passes below the chance level of $\ln 2$; the other two stall at it. Figure 8 places the latched unit beside three controls on the binary rule-switching task, under identical protocols and budget.

![Figure 8](out/fig_baselines.png)

**Figure 8.** Main comparison on the binary rule-switching task (ten seeds; error bars are 95% confidence intervals). All models use the default readout learning rate; a tuned ungated network reaches $0.809$ and a same-action oracle that knows where the boundaries fall reaches $0.956$ (Section 6.8), so the margin shown here overstates what tuning cannot recover. Parameter counts, including the readout: MLP 100,736; GLU 201,216; LSTM controller 102,033 (the same backbone plus a 16-unit LSTM cell and its output layer); latched unit 100,866 (the MLP plus one slow weight per hidden unit and the two global thresholds). These are the counts for the 784-128-2 network used in this section, not for the 8x8 digit network of Table 8A. **A note on which number belongs to which protocol.** Three values appear in this section and they are not interchangeable. The main comparison of Table 8 and Figure 8 gives $0.899$ for the latch against $0.563$ for the ungated network, ten seeds, default learning rate. The tuning study reported next gives $0.899$ against $0.563$ (untuned) and $0.809$ (tuned), because it trains a second set of models with the readout learning rate as a variable. The four-dataset sweep of Table 8A gives $0.902$ on the augmented digits version of the task, which is a different dataset protocol from the real-image subset. We keep the three separate rather than averaging them; what is common is the ordering, not the third decimal.

Ten seeds were run for each model. The latched unit reaches $0.899$ (95% CI $0.001$) against $0.563$ ($0.022$), $0.541$ ($0.009$) and $0.513$ ($0.002$) for the MLP, GLU and LSTM respectively; the paired differences are $+0.336$, $+0.359$ and $+0.387$, and they are positive for every seed, so the ordering does not depend on a favourable draw. An exact paired sign-flip test gives $p = 0.002$ for each of the three comparisons, the smallest value attainable with ten seeds; Holm correction across the three leaves $p \leq 0.006$. The GLU cannot track the rule, because its gate is a function of the current input and carries no state. The LSTM controller has state but does not learn to use it. Its accuracy is nearly the same for every seed on every configuration — twelve hyperparameter settings landed between 0.510 and 0.513, with a standard deviation below 0.002 — which says the controller is not learning a poor policy but failing to learn one at all: it settles on a gate value that is nearly constant, so the network behaves as though there were no controller. The distinction matters for how the result should be read: this is not a method that adapts badly, it is a method that does not adapt, and a substantially larger controller (64 hidden units, a four-value accuracy history, window 20, five epochs, learning rate $3\times10^{-3}$) reaches only 0.526, and a gate that flips a binary state on a noisy reward is evidently hard to discover by gradient descent, while the counter implements it directly. Giving the controller a *binary* output with a straight-through estimator (the same action as ours) does not help: it reaches 0.513, indistinguishable from the continuous version. We regard this as a robust negative result for the learned controller rather than as under-training (Section 8.4).

Two further controls sharpen the comparison, and both reduce the margin. (We note that the period-2 oscillation of Section 4 is characterised empirically, not analytically: we do not derive its period from the loop equations, and the phase diagram of Section 5 is likewise a measurement rather than a prediction.) The ungated baseline is sensitive to the learning rate of the readout. Raising it a hundredfold, from $10^{-3}$ to $10^{-1}$, takes the ungated network from $0.563$ to $0.809$ (five seeds). The advantage of the latch over a *tuned* ungated network is therefore $0.090$, not the $0.336$ obtained against the default rate.

The default rate is the one used for every model in Figure 8, so the comparison there is fair as a protocol, but it overstates what tuning alone cannot recover. A two-head readout is the strongest test of the action, and it passes it too. The two rules are exact inverses, so an alternative to flipping the sign is to keep two readout heads, one per rule, and switch between them; both can be trained during warm-up, so after a switch there is nothing to relearn. Driven by the same counter, this baseline reaches $0.888$ (five seeds) against $0.899$ for the latch, $0.857$ for the reset, and $0.956$ for an oracle that is told when the rule changes. Three different actions — flip, reset, switch head — land within $0.042$ of one another, and all sit below the oracle by roughly the detection delay. What the gate contributes is the decision of *when*, not the way it is implemented.

We also tuned the GLU readout over the same grid, because a comparison against an untuned gated baseline proves little. With a readout learning rate of $10^{-1}$ the GLU reaches $0.810 \pm 0.051$ (five seeds), against $0.809 \pm 0.011$ for the tuned ungated MLP and $0.899$ for the latch. Tuning therefore lifts the GLU to the same ceiling as the ungated network without lifting it past it: a gate whose state is a function of the current input cannot hold the decision, however well its readout is trained.

Detection and action can be separated. Using the same counter to trigger a *reset of the readout* rather than a sign flip gives 0.857 for the reset and 0.888 for the two-head switch against 0.899 for the flip: detection dominates, though the action is not free. Giving the reset its own oracle, which knows where the boundaries fall, gives $0.911$.

The picture is that detection is the expensive part and the action is cheap — a self-contained detector reaches 0.899 against the oracle's 0.956, without being told when the rule changes. This is also the non-trivial content of the design equation: Eq. (15) says what the detection costs in latency, and the oracle comparison says that this latency is the *only* cost.

## 6.9 Adaptation without labels

Everything above assumes that the rule change can be detected from errors, and that a gradient step is available to act on that detection. In a deployed system neither is guaranteed: labels are often unavailable, and what arrives instead is a scalar outcome, such as the fraction of the last batch that a downstream check accepted. This setting distinguishes the gate from gradient adaptation structurally rather than by a margin, so we tested it explicitly.

The protocol is the same binary task, trained normally with labels, after which the feature layer is frozen and the rule begins to flip every $B$ batches. From then on the model receives only the batch-level scalar; no per-example label is ever shown. Four conditions are compared: frozen (no adaptation), a policy-gradient update of the readout (REINFORCE, using the scalar as reward), the latched gate, and an oracle that is told when the rule flips. Three seeds, two adaptation epochs.

Frozen and policy-gradient adaptation are indistinguishable: $0.519$ and $0.531$. The latch reaches $0.906$, and the oracle $0.964$. The per-block pattern explains why. Without adaptation the accuracy alternates between about $0.99$ and $0.02$ as the rule flips; the policy-gradient update moves it not at all, because a single scalar per 64 examples carries too little information to estimate a gradient for a 128-dimensional readout, and the score-function estimator is swamped by its own variance. The gate needs one bit — whether the block was right or wrong — and it consumes that bit once per $K$ trials.

This is the clearest statement of what the counter buys, and it is a statement about the counter rather than about the gate. It is not a cheaper approximation to gradient adaptation: with one number per batch, a gradient cannot be estimated at all, whereas the counter consumes that number as a single bit. Which action the bit then drives is, as Section 6.8 shows, worth $0.03$; the bit itself is worth $0.35$. A two-head readout driven by the same counter would do as well, since both heads are trained while labels are still available. The qualification is that we did not tune the policy-gradient baseline exhaustively — a variance-reduced estimator, a learned baseline, or a longer horizon would narrow the gap — but the gap here is $0.35$, and the two computations differ in kind, not only in degree.

## 6.10 A real tabular benchmark where the gate never fires

The experiments above use synthetic and augmented benchmarks; to check that the mechanism is not an artefact of them we ran the same protocol on a real clinical tabular dataset (heart-statlog: 270 samples, 13 features, 44.4% positive). Both the warm-up and the adaptation stream are drawn from a stratified 70/30 split, so the adaptation is evaluated on held-out data. The readout learning rate is either $10^{-3}$ or $10^{-1}$, and the latch uses $r_{\mathrm{ref}} = 0.5$, $K = 2$, batch 32, $B = 20$, 30 epochs, five seeds.

The gate does nothing here, and the reason is diagnostic rather than disappointing. Its flip count is exactly zero in every seed: the readout re-fits the inverted rule within one or two batches, so the misaligned error rate falls almost immediately, the counter's drift becomes negative, and it is reset to zero before it ever reaches threshold. In this regime the change is *absorbable* — the readout has enough plasticity to undo it — and a detector that only fires when the error persists has nothing to detect. The numbers make the point: $0.862 \pm 0.062$ with no gate at the default readout rate ($10^{-3}$), $0.862 \pm 0.062$ with the latch (identical seed by seed), against $0.936 \pm 0.038$ for a readout tuned to $10^{-1}$. Raising the readout learning rate does not help the gate either, because the gate never engages in the first place.

We report this case because it bounds the claim in a way the synthetic benchmarks cannot. Detection is expensive only when the readout cannot absorb the change; on a low-dimensional, small-sample problem with a fast readout, plasticity and detection are substitutes, and plasticity wins without needing a gate. That is the same trade-off Section 6.8 measures from the other side, where a tuned baseline recovers most of the gate's advantage.

## 6.11 Summary of the section

A leaky slow state cannot hold a decision: it resets when performance recovers, giving a reproducible period-2 orbit.
- Replacing leaky integration with an integrate-and-fire counter (optionally preceded by a short warm-up) yields a gate that holds.
- Under the involution assumption the unit obeys a design equation, $T_{\mathrm{rec}} \approx K/(q-r_{\mathrm{ref}})$ with $\mathrm{Acc} = (1-q_0) - (q-q_0)T_{\mathrm{rec}}/B$, valid for $K < (q-r_{\mathrm{ref}})B/2$; it is first-order in $T_{\mathrm{rec}}/B$ and we report where it departs (Section 6.4).
- The equation is a design rule, not a discovery: its content is the assumption, and Section 7 shows what happens when the assumption fails.

---

# 7. When the gate can work at all: realizability, absorption, and the ten-class control

Section 6 established that the latched unit can hold a decision and that its recovery time is a design parameter. Both statements were conditional on an assumption (that the rule change is a sign inversion) and we deliberately deferred its justification. This section supplies it. We show that the gate's action is a label involution only for binary tasks (Lemma 1), that a gate which does not change is absorbed by the readout and therefore cannot matter, and that a gate which changes too often destroys the representation. Together these give a four-item checklist for deciding whether a gain-inversion gate is the right component for a problem.

## 7.1 Realizability

The gate acts on the hidden layer by elementwise multiplication, $h \mapsto (1+\alpha p)\odot h$, and the readout is linear, $z = W_o h + b_o$. With $\alpha = -2$ and $p \in \{0,1\}^n$ the action on the logits is

$$
z \;\mapsto\; -z + b_o' .
\tag{17}

$$

The additive term matters and we state it explicitly. Writing $z_k = (W_o h)_k + b_{o,k}$, the gated logit is $z'_k = -z_k + 2b_{o,k}$, so the shift differs across classes and the softmax invariance argument does not apply: a constant added to all logits would cancel, a per-class shift does not. Consequently the gate implements a permutation of the predicted labels only when $b_o$ is uniform across classes, and the cleanest way to meet that condition is to remove the bias, which is what the main comparison does. Under that condition the map is exactly $T: z \mapsto -z$ and the lemma applies. We are explicit about the scope: the experiments of Sections 4–6 use a readout without bias, so the gate's action is an exact sign flip there; with a learned bias it would be approximate only. The main comparison uses $b_o = 0$, which is what the lemma needs; the same result holds with a learned bias, but we do not claim the flip is then exact, only approximate. > **Lemma 1.** *Assume $b_o = 0$, so that the gate acts on the logits as $T(z) = -z$. Then $T$ induces a permutation of the predicted labels if and only if the number of classes is $C = 2$. For $C \ge 3$ no permutation $\pi$ satisfies $\arg\max(-z) = \pi(\arg\max z)$ for all $z$.* *Proof.* For $C=2$ the predicted label is $\mathbb{1}[z_1 > z_0]$, and $\arg\max(-z) = 1 - \arg\max(z)$: negation swaps the two labels, which is an involution. For $C \ge 3$, negation maps the region where class $k$ is most likely onto the region where $k$ is *least* likely, i.e. $\arg\max(-z) = \arg\min(z)$. Fix $k_1 \ne k_2$. Choose $z$ with $\arg\max z = k_1$ and $\arg\min z = k_2$; then $T$ maps a prediction of $k_1$ to $k_2$. Choose $z'$ with the same $\arg\max z' = k_1$ but $\arg\min z' = k_3 \ne k_2$; then $T$ maps the same prediction $k_1$ to $k_3$. A permutation would have to map $k_1$ to both $k_2$ and $k_3$, which is impossible. $\square$ Lemma 1 is the precise form of the intuition that a gain-inversion gate can "flip" a binary decision and nothing more. It also disposes of a natural but incorrect hope: that a per-channel gate could implement a richer label permutation. A per-channel gain produces a *diagonal* linear map on the hidden layer, which the linear readout can undo (see Section 7.2); the only non-redundant action it has is the global sign inversion, and that action is exhausted by Lemma 1. Two consequences follow immediately. - Binary rule switching is the only task family in which the gate can be, by itself, a rule switch. This is the family used throughout Sections 4–6.
- On a ten-class task no rule expressed as a label permutation is realizable. A gate that fires there does not switch rules; it perturbs the representation. A rule change need not be either fully expressible or fully inexpressible: it can invert the labels and at the same time permute the coordinates of the input. Only the first component is something the gate can address. The reason is algebraic and we state it as such: a permutation of the hidden coordinates is not a diagonal matrix, and a gate that multiplies the hidden layer by signs is diagonal, so the two cannot be the same operator. The permutation component has to be learned by the readout, exactly as it would be without a gate. We do not put a number on its cost, because any measurement of that cost is confounded with the regularising effect of the additional transformation. The boundary of the gate is thus narrow in a precise sense: it covers the sign-flip subspace and nothing else, which is what the rest of this section uses.The same reasoning predicts that the gate is useless against a shift that is not an inversion, and we checked this on the two standard non-stationary benchmarks. With the rotation angle, or a random pixel permutation, changing every block (the two standard benchmarks for this distinction [28,40]) the ungated network reaches 0.944 and 0.949 respectively; the latched unit reaches 0.932 and 0.949, i.e. it is neutral or slightly harmful. Periodic retraining of the readout, the obvious alternative, also fails to improve on the ungated baseline (0.937 and 0.945). Neither mechanism helps, and for the same reason: in both cases the network can learn a representation that is invariant to the shift, so the shift never becomes an error burst that either mechanism could exploit. The rule changes that matter to this unit are the ones that *cannot* be absorbed into the weights, and a label inversion is the canonical example.

### 7.1.1 Where the gate must sit

Lemma 1 bounds what a gate *on the hidden layer* can express, and the bound is a placement fact rather than a fact about bits. A gate that multiplies hidden units by signs applies a diagonal matrix; composing any number of such gates, or giving each channel its own bit, still yields a diagonal matrix, and a diagonal matrix cannot permute classes. Adding bits therefore buys nothing. What the gate can express is fixed by the axis it acts on.

This suggests the constructive counterpart. A gate that acts on the **class axis**, applying a $C \times C$ permutation to the logits, can implement any of the $C!$ relabellings at the cost of $C^2$ entries (or $O(C \log C)$ with a butterfly of swaps). The hidden-layer gate is the special case $C = 2$, where the only nontrivial permutation happens to be representable by a global sign.

We tested the two placements on a three-class task with the rule cycling through all six permutations every $B$ blocks, giving both the same oracle knowledge of when the rule changes, so that only expressivity differs. The sign gate reaches $0.645$ (three seeds), barely above the $0.333$ chance level and far below what the network achieves on the unpermuted task; the permutation gate reaches $0.989$. The difference is not in the detector, in the state, or in the training budget: it is the axis.

The design rule that follows is short. If the rule changes are relabellings of more than two classes, a hidden-layer sign gate is the wrong component, and no amount of state, hysteresis or counter threshold will fix it; the gate has to act on the class axis. The rest of this paper concerns what a hidden-layer gate can do when the task is binary, which is exactly the case where the two placements coincide.

## 7.2 Absorption: a stationary gate cannot matter

Suppose the gate is held at a fixed value $\bar p$ — either because it never fires, or because it fired once and stayed. The hidden layer is then multiplied by the fixed diagonal matrix $D = \mathrm{diag}(1 + \alpha \bar p_i)$. Since $\alpha = -2$ and $\bar p_i \in \{0,1\}$, every diagonal entry is either $1$ or $-1$, so $D$ is invertible. The readout can therefore absorb it exactly:

$$
z = W_o D\, h + b_o = (W_o D)\, h + b_o .
\tag{18}

$$

The argument assumes a linear readout. With a two-layer nonlinear readout the gate is no longer exactly absorbable, so we tested it directly: on the binary task that network reaches $0.482$ without a gate and $0.902$ with the latch. We also checked the absorption claim itself under a nonlinear readout on the ten-class task: a fixed gate gives $0.931$ against $0.922$ without a gate, so although the exact reparameterization argument no longer applies, the gate is still absorbed in practice. The unit's usefulness therefore does not rest on the linearity assumption; what changes is the *strength* of the absorption claim — with a nonlinear readout a stationary gate is no longer exactly a reparameterization, though it remains unhelpful. Equation (18) is the formal statement of a simple fact: a gate that does not change is a reparameterization, not a computation. It cannot alter the function class that the network can represent; at most it slows optimization, because the readout has to re-fit. We verified (18) on ten-class MNIST under a matched protocol (20,000 training images, two epochs, identical optimizer and schedule).

![Figure 9](out/fig8_absorption.png)

**Figure 9.** Ten-class MNIST under four gate regimes (matched protocol: 20,000 images, two epochs). Fixed gates, uniform or heterogeneous, are absorbed; only a gate that changes every batch destroys the representation. The three static regimes land within $0.010$ of one another ($0.923$, $0.924$ and $0.933$, three seeds each), which is the absorption that Section 7.2 explains. A fixed gate (uniform *or* heterogeneous) is invisible to the network, exactly as (18) predicts. When the gate is instead forced on from initialization and the readout must re-fit from scratch, we observe 0.902 against a 0.952 baseline at five epochs: a transient optimization cost, not a representational limit, and it disappears as training proceeds. This result corrects a natural but wrong reading of our earlier experiments. A heterogeneous gate is not inherently destructive; what is destructive is a heterogeneous gate that *keeps changing* — the fourth row.

## 7.3 Non-stationarity, and why it is the real constraint

The failure mode is the fourth regime in Figure 9. If the mask is resampled every batch, the function computed by the network changes on the same timescale as the weights that must learn it. The readout is chasing a moving target, and training does not converge: accuracy falls to $0.706$ and never recovers. Section 5 quantified the same effect with a different sweep: varying the gate update period $T$ from one batch to a full epoch on the ten-class task, accuracy rises monotonically from $0.18$–$0.37$ at $T \le 20$ to $0.79$ at $T = 160$ and $0.93$ for a fixed mask (Figure 3, Table 2). The two protocols differ — $T$ is a period, whereas the resampled mask changes every batch — but they agree that a gate on the learner's timescale is destructive. The gate must therefore be *slower than the learner*. The non-monotonicity at $T=1$, where accuracy recovers slightly to $0.37$ in Table 2, is itself informative: at that rate the mask is effectively averaged out, and the network settles into a mask-insensitive solution — a different regime from the resampled-mask case above, and the reason we report the two protocols separately. It is not a regime one would choose. Lemma 1 and the phase diagram together account for every regime we observed: a gate that does not change is absorbed ($0.923$ to $0.933$ on ten-class); a gate that changes rarely is the unit of Sections 4–6; a gate that changes every batch destroys the representation ($0.706$). Table 4 summarizes the comparison of the two failure modes. The first column of the table is Failure I, the second is Failure II. A gate that both holds its state and changes rarely is the unit of Sections 4–6. Failure I is the first without the second: the state does not persist, so the gate oscillates. Failure II is the second without the first: it holds, but it changes on the timescale of learning, so the function it computes is non-stationary.

The same attenuation appears when the task is made harder rather than the model wider. We repeated the switching experiment on CIFAR-10, classes cat and dog, with a two-convolution network and five seeds. After six warm-up epochs the network reaches 0.785 on the task, well short of saturation. Under rule switching the ungated network falls to $0.532 \pm 0.004$ and the latched unit to $0.578 \pm 0.031$; every latched seed exceeds every ungated seed, so the direction survives, but the unit recovers only about a third of what it loses, against almost all of it on the saturated digit task. This is what assumption (A1) predicts: a sign flip restores the prediction only if the readout is confident, and a partially trained convolutional network is not. The gate is therefore not tied to one dataset family, but its value is bounded by how well the readout has learned the task in the first place.

## 7.4 The ten-class control

We ran the ten-class task as a deliberate negative control. Following Lemma 1, no label permutation of ten classes is realizable by the gate, so the only question is what a firing gate does. Two answers were possible: it might be inert (absorbed) or destructive. Figure 9 shows that it is inert when stationary and destructive when non-stationary, and that the destructive case is a timescale effect rather than a symmetry effect. This control matters for how the paper should be read. It would be easy to summarize our results as "the unit does not work on ten-class problems". That summary would be wrong in an important way: the unit is *not applicable* there — Lemma 1 says no gain-inversion gate can implement a ten-class rule permutation, so the absence of a benefit is a statement about the task, not about the gate. What the gate does on such a task depends entirely on how fast it moves, and that is an engineering choice.

## 7.5 A four-item checklist

The results of Sections 5–7 reduce to four questions, in order. We recommend them as a checklist before adding a slow-state gate to a model.

1. **Is the change a relabelling of at most two classes?** By Lemma 1 a diagonal sign gate can express exactly one relabelling, the binary swap; for three or more classes it cannot express any permutation.

2. **Can a gate on the chosen axis express the change?** A hidden-layer sign gate can express only the binary swap; if the relabellings involve more than two classes, the gate must sit on the class axis (Section 7.1.1), where a $C \times C$ permutation costs $C^2$ entries.

3. **Is the recovery budget feasible?** Choose $K < (q-r_{\mathrm{ref}})B/2$, not $K < B/2$: the boundary moves with the error rate $q$ of a misaligned block, and only in the saturated case $q = 1$ does it reduce to half the block (Section 6.6).

4. **Is the change one the readout can absorb?** If it is, the gate is inert: the readout compensates and the state is a reparameterisation. This is why a *corrective* change may be fast — the oracle that flips every $B$ batches reaches $0.956$ — whereas a change that replaces the learned function must be slow (Section 5.4).

If the answers are yes, yes, yes and no, the component is a detector with a predictable cost, and any of the actions of Section 6.8 will do. Otherwise it is either inert or harmful, and tuning will not change that.

## 7.6 Summary of the section

A gain-inversion gate induces a label permutation only for binary tasks; this is exact, not approximate (Lemma 1).
- A gate that does not change is absorbed by the linear readout and cannot affect what the network computes. Empirically, fixed masks leave ten-class accuracy unchanged: $0.923$ without a gate, $0.924$ with a uniform mask, $0.933$ with a fixed per-channel mask (three seeds each).
- The only destructive regime is a gate that changes on the timescale of learning, and that is governed by the phase diagram of Section 5, not by the task's label structure.
- The four conditions above are necessary and, in our experiments, sufficient.

---

# 8. Discussion

## 8.1 What the two conditions mean in practice

Sections 6 and 7 reduce the design question to two properties that can be checked before a single training run. The first is realizability. A gain-inversion gate can implement a rule change only when that change is an involution of the predicted labels, which by Lemma 1 means a binary task with $z^{(B)} = -z^{(A)} + c$. This is a property of the task, not of the gate, and it can be read off the data: if the two rules are related by a sign inversion on the logits, the gate can express the change; otherwise it cannot, and no amount of training will make it. The second is timescale. The gate must be much slower than the learner: its update period has to exceed the readout's adaptation time, which is measurable in a short perturbation run (Section 5.3). A gate that moves with the learner does not merely fail to help — it prevents learning altogether. If both hold, the recovery time after a switch is a design parameter, $T_{\mathrm{rec}} \approx K/(q - r_{\mathrm{ref}})$, and the accuracy cost is $(q-q_0)T_{\mathrm{rec}}/B$. A designer can therefore choose the recovery budget directly. The constraint $K < (q-r_{\mathrm{ref}})B/2$ follows from the counter dynamics once one step is made explicit. Equation (15) assumes that every trial of a misaligned block is wrong, i.e. an error rate $q = 1$. Relaxing that, the counter gains $64(q-r_{\mathrm{ref}})$ in expectation per batch while it is misaligned, so the flip arrives after

$$
T_{\mathrm{rec}} \;\approx\; \frac{K}{q - r_{\mathrm{ref}}}
$$

batches, the block accuracy is $(1-q_0) - (q-q_0)T_{\mathrm{rec}}/B$, and the validity condition reads $K < (q - r_{\mathrm{ref}})B/2$, which reduces to $K < B/2$ only in the saturated case $q = 1$. This is also the missing half of the explanation for the numerical discrepancy noted in Section 6.5: on the augmented digit task the model is close to saturated, $q \approx 1$ and $T_{\mathrm{rec}} \approx K$; on the real MNIST subset $q$ is measured at $0.94$–$0.97$ and the recovery is correspondingly longer. The boundary is therefore not a fixed half of the block: it moves with how often the ungated model is right by chance. The same measurement tells us where the first-order account stops. Measuring the misaligned error rate directly gives $\hat q = 0.97, 0.97, 0.94, 0.94$ for $K = 2, 5, 10, 16$, i.e. it barely moves with the threshold, so the deviation between prediction and measurement cannot be attributed to a varying $q$. The predicted recovery times are $3.2, 8.0, 16.9, 27.0$ batches against measured $2.7, 6.3, 17.1, 19.6$. The agreement is good while the recovery is short compared with the block, and the prediction exceeds the measurement once recovery approaches the block length; the reason is that the block itself censors the recovery — a flip that would arrive after the block has ended never arrives, so the measured mean is pulled below the prediction rather than above it. Threshold overshoot, which we ignore in the approximation, pushes in the opposite direction and is not what produces the discrepancy. We therefore present the design equation as a first-order account, accurate where it is meant to be used, rather than as an exact law. We expect the second condition to be the more useful of the two in practice, because it is invisible unless measured. A gate that is too fast looks, in a training curve, like a model that will not converge — and the natural response is to tune the learning rate or add capacity. The phase diagram says neither will help.

## 8.2 Where else the gate could sit

One result does not belong to the detection story and we keep it out of the abstract for that reason. A gate that multiplies hidden units by signs applies a diagonal matrix, and a diagonal matrix cannot permute classes: it realises exactly one relabelling, the binary swap. Moving the gate to the class axis, where it applies a C x C permutation, realises all C! of them; on a three-class task the diagonal gate reaches 0.645 and the class-axis gate 0.989. This is a statement about expression rather than detection, and it comes at a price the detection story does not have: beyond two classes the system needs to know which permutation is in force, which is more than one bit of information. We report it here as a boundary of the component rather than as a contribution of the paper.

## 8.3 Relation to the biology

The unit was motivated by plateau potentials in layer-5 pyramidal neurons [41]: a thresholded, slowly integrating dendritic state that modulates a fast somatic pathway and is terminated by inhibition [1,2]. Two features of that literature shaped the design. First, the plateau is *thresholded* (it is all-or-none, not graded) which is the origin of the discrete gate. Second, its termination is *asymmetric*: the same inhibition that has no effect before a plateau has a large effect once it is established, which is the origin of the hysteresis. We stop short of claiming a model of the plateau, for a specific reason. In the unit studied here the self-sustaining term is zero: the state is held by a counter, not by its own dynamics. A plateau potential holds itself up. Our latch is therefore a functional analogue (a decision that persists) rather than a mechanism, and Section 3.7 says so explicitly. Adding the self-sustaining term ($\gamma > 0$) is a natural extension, but our pilot experiments did not produce a stable gate: accuracy fell monotonically as $\gamma$ increased (0.66 at $\gamma=0$, 0.51 at $\gamma=0.03$). The reason is visible in Eq. (3): the self-sustaining term raises the equilibrium of the *failing* state to $\sigma(-w_s) + \gamma/\lambda$, which makes the gate harder to release, not easier. We therefore report the self-sustaining variant as an open question rather than a result.

## 8.4 Limitations

We list the limitations that a reviewer should weigh, in decreasing order of importance, following the three boundaries stated in Section 1.5. **Task family.** The working regime is supported by four datasets but one task family. By Lemma 1 the gate can only switch binary rules, and our positive evidence comes from four binary datasets spanning three modalities — two class pairs from handwritten digits, a tabular medical dataset, and a chemical one. All four are small, canonical benchmarks, and none has the noise or class imbalance of an application. The ten-class experiments establish what the gate *cannot* do, not that the binary result extends to every rule-switching problem. **Compute.** Every number in this paper comes from a model trainable on a laptop CPU in minutes: hidden widths of 32 to 128 in the main experiments, a separate sweep to 512 (Section 6.5.3), tens of thousands of examples, and no pretraining. This is a deliberate choice — the claims are about mechanism, and the scale is the smallest at which the mechanism can be isolated — but it also bounds what the paper can say. **The models are small.** The main experiments use hidden widths of 32 to 128 units, and a separate sweep goes to 512 (Section 6.5.3); we also repeat the main experiment with convolutional and self-attention backbones (Section 6.5.5), and repeat it with a two-layer nonlinear readout (Section 7.2); the effect is present in all three cases. What is tested is scale up to 512 hidden units (Section 6.5.3); beyond that the margin over an ungated network is expected to keep shrinking, since the gate substitutes for capacity rather than adding to it. No hardware validation is attempted either: the mapping from the counter to a threshold-switching device is argued in Section 2.5 but not simulated. Nor are the rule switches observed rather than induced (no static benchmark contains them) and the datasets, though real and of three modalities, are small canonical ones. Finally, the margin over a carefully tuned ungated network is 0.090 rather than 0.3 (Section 6.8): tuning the readout recovers much of what the gate provides, and the gate's case rests on doing so without knowing when the rule changes. The design equation assumes an exact inverse and a saturated readout. Three configurations make the gate *silently* inert, and a reader should know them because none produces an error message. The first is a long block, a low-dimensional problem, or a high readout rate: the readout converges before the counter reaches $K$, so the error never persists and the counter is reset to zero at every step (Section 6.10 and the $B = 80$ rows of Table 7 are two instances). The second is a weak drift: if the per-step error never exceeds the counting threshold, a per-batch counter cannot accumulate even when the rule has changed. The third is high-variance noise: occasional low-error batches repeatedly reset the counter to zero, so a change that is real but intermittently masked goes undetected.

Assumption (A1) holds cleanly only when the two rules are exact inverses and the model is confident. For noisy or partially overlapping rules the recovery time should be longer than $K$, and we have not characterized the degradation. The self-sustaining variant is not evaluated. As above, $\gamma > 0$ behaved poorly in pilot runs, and the claim that it is *not* needed rests on the latch working without it. The LSTM baseline may still be under-tuned. Twelve hyperparameter configurations (learning rate, hidden size, truncation window) all landed between 0.510 and 0.513, which we read as a robust negative result. But we did not search over architectures, and a reviewer could reasonably ask for an LSTM with a different inductive bias. The seed count is not uniform. Ten seeds for the main comparison, five for the tuned baselines, the action and oracle comparison, the long-horizon run and the real tabular benchmark, three for the K sweep, the four datasets, the band sweep, the backbones, the width sweep and the ten-class control. The effect sizes are large relative to the seed variance throughout, but the tables are not uniformly powered.

## 8.5 What should transfer beyond this unit

The specific unit is narrow, but two of the results are not. The **absorption argument** applies to any module inserted between a hidden layer and a linear readout: if the module's output is a fixed invertible linear map of the hidden layer, the readout can undo it. A stationary gate, a fixed mask, or a constant scaling are all reparameterizations. This is worth stating because such modules are often evaluated only in their stationary regime, where they cannot do anything. The **timescale requirement** applies to anything that changes the *function* during training — gating, routing, expert selection, thresholded memory writes. In each case the relevant quantity is the ratio between the module's update period and the learner's adaptation time, and in each case the ratio is measurable. We would expect a phase diagram of the kind in Figure 3 to be informative for mixture-of-experts routing, where the router is typically updated every step and the experts are updated continuously [42,43]. The methodological recommendations of Section 3.6 transfer directly: report per-block accuracy for stateful modules, instrument the gate (trigger rate, flips per block, gain drift), and verify that the state is held before computing any recovery-time metric. In our own experiments the naive metric was misleading by a factor of five (Section 4.2).

## 8.6 On reporting a bounded result

This paper reports a component that works in a narrow regime and fails outside it, with the boundary stated as a checkable condition. We think this is the appropriate form for work on architectural components, for two reasons. First, the alternative (reporting the favourable regime and leaving the rest to the reader) produces units that are adopted and then quietly abandoned. The failure modes we document here (oscillation, collapse under fast updating) are not specific to our unit; they are the two ways a stateful gate can fail, and a paper that reports only the working case would not warn anyone about them. Second, a bounded result is more useful to a designer than an average. Knowing that the gate is absorbed on ten-class tasks and destructive under fast updating tells a practitioner when *not* to use it, which is the decision they actually face.

---

## 8.7 Future directions

Four questions follow from the results, in the order in which we would pursue them. From counters to physical bistability. The latch in this paper is a counter with an explicit reset, not a self-sustaining state. The obvious next step is to test whether a truly bistable state (a device or a dynamical system that holds itself up once set) reproduces the design equation or replaces it with a different one. The biology suggests it can: plateau potentials persist without an external counter, and their termination is active rather than passive [1,2,41]. Our pilot runs with a self-sustaining term were discouraging (Section 8.4), but they used the same leaky measurement of evidence that Section 4 identified as the root cause of the oscillation. A cleaner design would couple a self-sustaining state to an error-triggered reset, which is closer to what the physiology describes than either of our variants. **Beyond the involution.** Lemma 1 bounds the present unit to binary rule changes, and it is worth asking what the minimal modification is that lifts the bound. The natural candidates are the components that already exist for other reasons: a key-value memory that can be rewritten with a permutation [21], retrieval over an external index [23], or a router that selects among experts [42]. Each of these can implement a ten-class permutation in a way a gain cannot. What is not known is whether the timescale condition of Section 5 survives the substitution (a router that changes every step is exactly the failure mode we measured) and whether the design equation has an analogue in terms of the number of keys that must be rewritten. Automatic calibration of the timescale. The criterion of Section 5.4 requires the designer to measure $\tau_{\mathrm{adapt}}$ and set the update period from it. This is a single short experiment, but it is done by hand and it must be redone whenever the learner changes. The two-timescale analysis of stochastic approximation [31] suggests a more principled route: treat the update period as a slow variable and adapt it from the observed recovery, so that the separation is maintained rather than tuned. Whether such a scheme is stable (the update period and the gate state can interact) is an open question, and one that our phase diagram would make easy to test. **Hardware in the loop.** The unit was chosen partly because a thresholded, hysteretic, non-volatile state is what threshold-switching devices provide [3,4]. But device-level variability acts on exactly the parameters that the design equation assumes are known: the counter threshold becomes a distribution, the flip may be partial, and the refractory period may drift. In-memory computing with resistive devices already shows that analogue variability can be absorbed at the network level [44], and the natural experiment is to ask whether the design equation survives a measured (rather than idealized) threshold distribution. If it does, the unit becomes a candidate for on-chip adaptation; if it does not, the variability sets a floor on $B$ that no amount of training removes. A fifth question, which we regard as the most likely to be productive, is whether the gate can serve as a task-identification signal in a continual-learning setting. Work on catastrophic forgetting [18,19] addresses interference between tasks that share a network; a held one-bit decision about which task is current is the minimal version of that problem, and it is the one our unit is built to make. The difficulty is the same as in Section 5: task boundaries arrive on the data's timescale, and the gate must not follow them faster than the network can.

---

# 9. Conclusion

We set out to ask when a slow, thresholded gate can help a network adapt to a change of rule, and the answer turned out to be mostly about the gate's *timing* rather than its *action*.

The first result is the one that surprised us. With the same detector deciding when to act, three quite different actions — flipping the sign of the hidden layer, resetting the readout, and switching to a second readout head trained on the other rule — reach $0.899$, $0.857$ and $0.888$ against $0.956$ for an oracle that is told when the rule changes. The three actions differ by $0.042$; the distance to the oracle, which is the detection delay, accounts for the rest. A unit of this kind is therefore not primarily a way of *representing* a rule change. It is a way of *noticing* one, and the action that follows is close to a free choice.

The second result is that the detector has a name and an accounting. The counter is a cumulative-sum scheme whose reference value is set between the aligned and misaligned error rates ($r_{\mathrm{ref}} = 0.35$ in our runs), and its recovery time follows from the counter dynamics rather than from a fit: $T_{\mathrm{rec}} \approx K/(q - r_{\mathrm{ref}})$, where $q$ is the error rate while the gate is misaligned and $r_{\mathrm{ref}}$ is the reference rate against which it is compared. Block accuracy is therefore $(1-q_0) - (q-q_0)T_{\mathrm{rec}}/B$, and the gate is worth using only when $K < (q-r_{\mathrm{ref}})B/2$, which reduces to the familiar $K < B/2$ only in the saturated case. Two failures precede this: a leaky integrator is self-defeating, because success opens the gate and the inversion destroys that success, giving a period-2 oscillation that we measured and that the sign convention merely mirrors; and a gate that changes on the learning timescale destroys training, though only when the change is not a correction of the error the gate is responding to.

The third result is a boundary that no amount of state can move. A gate that multiplies hidden units by signs applies a diagonal matrix, and a diagonal matrix cannot permute classes; it can express exactly one relabelling, the binary swap. A gate that acts on the class axis expresses any of the $C!$ ($0.989$ against $0.645$ on a three-class task). The limitation of the unit studied here is thus not that its state is too simple or its threshold badly chosen. It was placed on the wrong axis for anything beyond two classes.

We close with the boundary rather than the result, because the boundary is what a designer needs. Before adding a thresholded state to a model, four questions are worth asking: is the change it is meant to track a relabelling of at most two classes; is the gate's action on the right axis; is the recovery budget $K$ consistent with the block it operates in; and is the change one the readout can absorb. If the answers are yes, yes, yes and no, the component is a detector with a predictable cost and almost any action will do. If not, it is either inert or harmful, and tuning will not change that.

Everything above is stated for binary rule inversion on laptop-scale models, and Section 8.4 is explicit about where that scope ends: multi-class relabellings need a gate on a different axis, noisy or partially overlapping rules need a longer recovery than the law predicts, and none of the numbers is claimed to survive at large scale. The contribution we would defend is the boundary itself — the conditions under which a slow gate is a detector rather than a decoration — and the boundary is what we expect to transfer.

One qualification follows from Section 6.10 and we state it rather than leave it implicit. Saying that detection is the bottleneck assumes the change is *not* absorbable by the readout. Where it is — low-dimensional, small-sample problems with a fast readout — plasticity and detection are substitutes rather than complements, and a tuned readout matches or beats the gate while a latch never fires. The claim of this paper is therefore conditional on the setting: it applies when the change is expensive to re-fit, which is where a detector earns its keep.

---

## CRediT authorship contribution statement

**Xiaojing Liu:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Writing – original draft, Supervision. **Wenchao Sun:** Validation, Investigation, Data curation, Writing – review & editing. **Song Wang:** Methodology, Software, Visualization. **Fang Chen:** Resources, Project administration, Writing – review & editing.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data availability

The code, the trained configurations and all raw result tables, including per-seed values for every figure, are archived at https://github.com/No01379/hsg-slow-gates under the tag v2.0, which identifies the exact version used here. They are also provided to reviewers on request.

## Declaration of generative AI use

During the preparation of this work the authors used generative AI tools (DeepSeek and Gemini) to assist with drafting and language editing. The tools were not used to generate references, to produce or alter figures, or to collect data. Every one of the 44 references was checked against its DOI or arXiv record by the authors; every figure was produced by the authors' own code from the raw result files archived in the data availability statement; and every number reported in the text and tables was recomputed from those files during the final preparation of the manuscript. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.

## References

[1] M.A. Larkum, A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex, Trends in Neurosciences 36 (3) (2013) 141–151. https://doi.org/10.1016/j.tins.2012.11.006

[2] K.C. Bittner, A.D. Milstein, C. Grienberger, S. Romani, J.C. Magee, Behavioral time scale synaptic plasticity underlies CA1 place fields, Science 357 (6355) (2017) 1033–1036. https://doi.org/10.1126/science.aan3846

[3] Y. Xiao, et al., Bio-plausible reconfigurable spiking neuron for neuromorphic computing, Science Advances 11 (6) (2025) eadr6733. https://doi.org/10.1126/sciadv.adr6733

[4] Z. Liu, et al., A memristor-based adaptive neuromorphic decoder for brain–computer interfaces, Nature Electronics 8 (2025) 362–372. https://doi.org/10.1038/s41928-025-01340-2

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

[18] J. Kirkpatrick, et al., Overcoming catastrophic forgetting in neural networks, Proceedings of the National Academy of Sciences 114 (13) (2017) 3521–3526. https://doi.org/10.1073/pnas.1611835114

[19] R.M. French, Catastrophic forgetting in connectionist networks, Trends in Cognitive Sciences 3 (4) (1999) 128–135. https://doi.org/10.1016/S1364-6613(99)01294-2

[20] A. Graves, G. Wayne, I. Danihelka, Neural Turing machines, arXiv:1410.5401, 2014.

[21] A. Graves, et al., Hybrid computing using a neural network with dynamic external memory, Nature 538 (7626) (2016) 471–476. https://doi.org/10.1038/nature20101

[22] J. Weston, S. Chopra, A. Bordes, Memory networks, in: Proceedings of ICLR, 2015. arXiv:1410.3916

[23] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, D. Kiela, Retrieval-augmented generation for knowledge-intensive NLP tasks, in: Advances in Neural Information Processing Systems, 2020. arXiv:2005.11401

[24] I.J. Goodfellow, M. Mirza, D. Xiao, A. Courville, Y. Bengio, An empirical investigation of catastrophic forgetting in gradient-based neural networks, arXiv:1312.6211, 2013.

[25] F. Zenke, B. Poole, S. Ganguli, Continual learning through synaptic intelligence, in: Proceedings of ICML, 2017, pp. 3987–3995. arXiv:1703.04200

[26] G.I. Parisi, R. Kemker, J.L. Part, C. Kanan, S. Wermter, Continual lifelong learning with neural networks: a review, Neural Networks 113 (2019) 54–71. https://doi.org/10.1016/j.neunet.2019.01.012

[27] M. De Lange, et al., A continual learning survey: defying forgetting in classification tasks, IEEE Transactions on Pattern Analysis and Machine Intelligence 44 (7) (2021) 3366–3385. https://doi.org/10.1109/TPAMI.2021.3057446

[28] G.M. van de Ven, A.S. Tolias, Three scenarios for continual learning, arXiv:1904.07734, 2019.

[29] R. Hadsell, D. Rao, A.A. Rusu, R. Pascanu, Embracing change: continual learning in deep neural networks, Trends in Cognitive Sciences 24 (12) (2020) 1028–1040. https://doi.org/10.1016/j.tics.2020.09.004

[30] N. Cesa-Bianchi, G. Lugosi, Prediction, Learning, and Games, Cambridge University Press, Cambridge, 2006. https://doi.org/10.1017/CBO9780511546921

[31] V.S. Borkar, Stochastic Approximation: A Dynamical Systems Viewpoint, Cambridge University Press, Cambridge, 2008.

[32] A.N. Burkitt, A review of the integrate-and-fire neuron model: I. Homogeneous synaptic input, Biological Cybernetics 95 (1) (2006) 1–19. https://doi.org/10.1007/s00422-006-0068-6

[33] Y. Bengio, N. Léonard, A. Courville, Estimating or propagating gradients through stochastic neurons for conditional computation, arXiv:1305.2982, 2013.

[34] D.P. Kingma, J. Ba, Adam: a method for stochastic optimization, in: Proceedings of ICLR, 2015. arXiv:1412.6980

[35] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, Gradient-based learning applied to document recognition, Proceedings of the IEEE 86 (11) (1998) 2278–2324. https://doi.org/10.1109/5.726791

[36] F. Pedregosa, et al., Scikit-learn: machine learning in Python, Journal of Machine Learning Research 12 (2011) 2825–2830. arXiv:1201.0490

[37] J. Foss, A. Longtin, B. Mensour, J. Milton, Multistability and delayed recurrent loops, Physical Review Letters 76 (5) (1996) 708–711. https://doi.org/10.1103/PhysRevLett.76.708

[38] E.S. Page, Continuous inspection schemes, Biometrika 41 (1–2) (1954) 100–115. https://doi.org/10.1093/biomet/41.1-2.100

[39] G. Lorden, Procedures for reacting to a change in distribution, The Annals of Mathematical Statistics 42 (6) (1971) 1897–1908. https://doi.org/10.1214/aoms/1177693055

[40] D. Lopez-Paz, M. Ranzato, Gradient episodic memory for continual learning, in: Advances in Neural Information Processing Systems, 2017, pp. 6467–6476. arXiv:1706.08840

[41] G. Major, M.E. Larkum, J. Schiller, Active properties of neocortical pyramidal neuron dendrites, Annual Review of Neuroscience 36 (2013) 1–24. https://doi.org/10.1146/annurev-neuro-062111-150343

[42] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean, Outrageously large neural networks: the sparsely-gated mixture-of-experts layer, in: Proceedings of ICLR, 2017. arXiv:1701.06538

[43] W. Fedus, B. Zoph, N. Shazeer, Switch transformers: scaling to trillion parameter models with simple and efficient sparsity, Journal of Machine Learning Research 23 (120) (2022) 1–39. arXiv:2101.03961

[44] D. Ielmini, H.-S.P. Wong, In-memory computing with resistive switching devices, Nature Electronics 1 (2018) 333–343. https://doi.org/10.1038/s41928-018-0092-2
