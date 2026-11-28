"""HSG 第 1 周门槛：toy 任务上的梯度流与门控可用性。

任务：二进制序列，规则每 20 试次翻转；y = x XOR rule。
单元：u = w_u*x + b;  s_t 为慢状态;  p 为迟滞门控;  z = (1+alpha*p)*u + beta
     s_t = (1-lam)*s_{t-1} + lam*sigma(w_s * r_t)   (lam = 1/tau_s_trials)
     r_t: sym = +-1 (对/错);  err = 0/-1 (只记错)
     centered: s <- s - 0.5  (修 sigma(0)=0.5 的偏置)

反传：截断 BPTT(窗口 K) + 直通估计(STE)。前向硬阈值，反向用 sigmoid 代理。
"""
import numpy as np
import math

BLOCK = 20
K = 10          # BPTT 窗口
TAU_S = 10.0    # 慢通路时间常数（试次为单位）
LAM = 1.0 / TAU_S
KT = 0.05       # 代理温度


def sig(x):
    if x > 30.0:
        return 1.0
    if x < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def bce(z, y):
    return max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))


def make_task(n, seed, block=BLOCK):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n).astype(float)
    rule = ((np.arange(n) // block) % 2).astype(float)
    y = np.logical_xor(x, rule).astype(float)
    return x, y, rule


class Adam:
    def __init__(self, keys, lr=3e-2):
        self.lr, self.b1, self.b2, self.eps = lr, 0.9, 0.999, 1e-8
        self.m = {k: 0.0 for k in keys}
        self.v = {k: 0.0 for k in keys}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (math.sqrt(vh) + self.eps)


def run(r_mode='sym', centered=False, th_on=0.58, th_off=0.46,
        n_trials=5000, epochs=30, seed=0, lr=3e-2, w_s0=0.5, tau_s=10.0, alpha0=-0.5):
    x, y, rule = make_task(n_trials, seed)
    lam = 1.0 / tau_s
    p_obj = {'w_u': 2.0, 'b': 0.0, 'alpha': alpha0, 'beta': 0.0, 'w_s': w_s0}
    opt = Adam(p_obj.keys(), lr=lr)

    hist = {'acc': [], 'trig': [], 'grad': [], 'alpha': [], 'w_s': [], 's': []}
    s_all = np.zeros(n_trials)
    p_all = np.zeros(n_trials)
    s_state = 0.5

    for ep in range(epochs):
        g_acc = {k: 0.0 for k in p_obj}
        gnorm = 0.0
        nupd = 0
        i = 0
        while i < n_trials:
            end = min(i + K, n_trials)
            # 记录前向，供反传
            cache = []
            s_prev = s_state
            for t in range(i, end):
                # 门控取上一试次末的状态（不偷看本试次奖惩）
                s_eff = s_prev - 0.5 if centered else s_prev
                p = 1.0 if s_eff >= th_on else (0.0 if s_eff <= th_off else cache[-1]['p'] if cache else 0.0)
                u = p_obj['w_u'] * x[t] + p_obj['b']
                z = (1.0 + p_obj['alpha'] * p) * u + p_obj['beta']
                pr = sig(z)
                correct = (pr > 0.5) == (y[t] > 0.5)
                r = (1.0 if correct else -1.0) if r_mode == 'sym' else (0.0 if correct else -1.0)
                a = sig(p_obj['w_s'] * r)
                s_new = (1 - lam) * s_prev + lam * a
                cache.append(dict(t=t, p=p, u=u, pr=pr, r=r, a=a, s_prev=s_prev, s_eff=s_eff))
                s_prev = s_new
                s_all[t] = s_new
                p_all[t] = p
            # 反向
            g_s = 0.0
            g = {k: 0.0 for k in p_obj}
            for c in reversed(cache):
                t = c['t']
                dz = c['pr'] - y[t]
                g['alpha'] += dz * c['p'] * c['u']
                du = dz * (1.0 + p_obj['alpha'] * c['p'])
                g['w_u'] += du * x[t]
                g['b'] += du
                g['beta'] += dz
                dp = dz * p_obj['alpha'] * c['u']
                # STE: p 对 s_eff 的代理梯度
                se = c['s_eff']
                dpds = dp * (KT * math.exp(-(se - th_on) / KT)) / (1 + math.exp(-(se - th_on) / KT)) ** 2
                g['w_s'] += g_s * lam * c['a'] * (1 - c['a']) * c['r']
                g_s = dpds + g_s * (1 - lam)
            for k in g:
                g_acc[k] += g[k]
            gnorm += abs(g['w_s'])
            nupd += 1
            s_state = s_prev
            i = end

        for k in g_acc:
            g_acc[k] /= max(nupd, 1)
        opt.step(p_obj, g_acc)

        acc = _acc_recompute(p_obj, x, y, p_all, centered, th_on, th_off, s_all)
        hist['acc'].append(acc)
        hist['trig'].append(float(np.mean(p_all)))
        hist['grad'].append(gnorm / max(nupd, 1))
        hist['alpha'].append(p_obj['alpha'])
        hist['w_s'].append(p_obj['w_s'])
        hist['s'].append(s_all.copy())

    pc = abs(np.corrcoef(p_all, rule)[0, 1]) if np.std(p_all) > 0 else 0.0
    tail = slice(-1000, None)
    res = dict(acc=hist['acc'][-1], acc_tail=float(hist['acc'][-1]),
               trig=float(np.mean(p_all)), trig_tail=float(np.mean(p_all[tail])),
               p_rule_corr=float(pc), grad_last=float(hist['grad'][-1]),
               grad_max=float(max(hist['grad'])), w_s=float(p_obj['w_s']),
               alpha=float(p_obj['alpha']), hist=hist)
    return res


def _acc_recompute(p, x, y, p_all, centered, th_on, th_off, s_all):
    # 用记录的 p 重算最后 1000 试次的正确率
    n = len(x)
    idx = np.arange(n - 1000, n)
    w_u, b, al, be = p['w_u'], p['b'], p['alpha'], p['beta']
    u = w_u * x[idx] + b
    z = (1 + al * p_all[idx]) * u + be
    pred = (z > 0).astype(float)
    return float(np.mean(pred == y[idx]))


if __name__ == '__main__':
    cfgs = [
        ('sym_inner  r=+-1, θ=0.58/0.46', dict(r_mode='sym', centered=False, th_on=0.58, th_off=0.46)),
        ('sym_outer  r=+-1, θ=0.612/0.44', dict(r_mode='sym', centered=False, th_on=0.612, th_off=0.44)),
        ('err_inner  r=0/-1, θ=0.58/0.46', dict(r_mode='err', centered=False, th_on=0.58, th_off=0.46)),
        ('err_cent   r=0/-1, 中心化', dict(r_mode='err', centered=True, th_on=0.10, th_off=-0.02)),
        ('sym_cent   r=+-1, 中心化', dict(r_mode='sym', centered=True, th_on=0.115, th_off=-0.055)),
    ]
    out = {}
    print(f"{'config':32s} {'acc':>6s} {'trig':>6s} {'|corr|':>6s} {'grad':>9s} {'w_s':>7s} {'alpha':>7s}")
    for name, kw in cfgs:
        r = run(n_trials=5000, epochs=30, seed=0, **kw)
        out[name] = r
        print(f"{name:32s} {r['acc']:6.3f} {r['trig']:6.3f} {r['p_rule_corr']:6.3f} "
              f"{r['grad_last']:9.2e} {r['w_s']:7.3f} {r['alpha']:7.3f}")
    np.save('out/toy_results.npy', {k: {kk: vv for kk, vv in v.items() if kk != 'hist'} for k, v in out.items()}, allow_pickle=True)
    import pickle
    with open('out/toy_hist.pkl', 'wb') as f:
        pickle.dump({k: v['hist'] for k, v in out.items()}, f)
