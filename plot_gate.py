import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import toy_gate as T

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

base = dict(r_mode='sym', th_on=0.55, th_off=0.45, w_s0=2.0, tau_s=10,
            n_trials=5000, epochs=30)

cold = T.run(alpha0=-0.5, **base)
warm = T.run(alpha0=-2.0, **base)

alphas = [-0.5, -1.0, -1.5, -2.0, -2.5]
accs, trigs = [], []
for a in alphas:
    r = T.run(alpha0=a, **base)
    accs.append(r['acc']); trigs.append(r['trig'])
    print(f"alpha0={a:5.2f}  acc={r['acc']:.3f}  trig={r['trig']:.3f}  corr={r['p_rule_corr']:.3f}")

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
n = 400
x, y, rule = T.make_task(5000, 0)

for k, (res, tag) in enumerate([(cold, 'alpha0=-0.5 (cold)'), (warm, 'alpha0=-2.0 (warm)')]):
    s = res['hist']['s'][-1][:n]
    a = ax[0, k]
    a.axhline(0.55, ls='--', c='r', lw=.8, label='theta_on')
    a.axhline(0.45, ls='--', c='g', lw=.8, label='theta_off')
    a.plot(s, lw=1, c='C0', label='s(t)')
    a2 = a.twinx()
    a2.fill_between(range(n), 0, rule[:n], step='post', alpha=.12, color='k')
    a2.set_ylim(0, 1.2); a2.set_yticks([])
    a.set_title(tag); a.set_xlabel('trial'); a.set_ylabel('slow state s')
    a.legend(fontsize=7, loc='upper right')

ax[1, 0].bar([str(a) for a in alphas], accs, color='C0')
ax[1, 0].axhline(0.5, ls=':', c='k'); ax[1, 0].set_ylim(0, 1)
ax[1, 0].set_title('final accuracy vs alpha init'); ax[1, 0].set_ylabel('acc')

ax[1, 1].bar([str(a) for a in alphas], trigs, color='C1')
ax[1, 1].set_ylim(0, 1); ax[1, 1].set_title('trigger rate vs alpha init')
ax[1, 1].set_ylabel('P(p=1)')

plt.tight_layout(); plt.savefig('out/gate_probe.png', dpi=110)
print('saved out/gate_probe.png')
