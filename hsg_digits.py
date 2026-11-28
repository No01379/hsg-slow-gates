"""真实手写数字（sklearn 内置 digits，8x8）上的规则反转实验。

用途：检验「规则切换下门控落入 2-周期」这一结论是否依赖合成数据。
数据：digits 的 3 vs 8 两类（真实图像），加高斯噪声扩到 6 万样本。
任务：规则每 40 个 batch 反转（y -> 1-y）。
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

torch.set_num_threads(4)
BLOCK = 40


def build(n_total=60000, noise=0.15, seed=0):
    d = load_digits()
    m = np.isin(d.target, [3, 8])
    X = d.data[m].astype(np.float32) / 16.0
    y = (d.target[m] == 8).astype(np.int64)
    rng = np.random.default_rng(seed)
    rep = n_total // len(X) + 1
    Xa = np.repeat(X, rep, axis=0)[:n_total]
    ya = np.repeat(y, rep)[:n_total]
    Xa = Xa + noise * rng.standard_normal(Xa.shape).astype(np.float32)
    return torch.from_numpy(Xa), torch.from_numpy(ya)


class Net(nn.Module):
    def __init__(self, n=64, mode='E6', alpha0=-2.0, tau_s=10.0, w_s0=2.0):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2)
        self.w_s = nn.Parameter(torch.full((n,), w_s0))
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        self.tau_s, self.mode, self.n = tau_s, mode, n
        self.th_on, self.th_off = torch.tensor(0.6), torch.tensor(0.4)

    def calib(self, hist):
        s = torch.stack(hist); mid = s.median()
        w = 0.5 * (s.quantile(.75) - s.quantile(.25)).clamp_min(1e-3)
        self.th_on, self.th_off = mid + w, mid - w

    def gate(self, s, p_prev):
        if self.mode == 'E0': return torch.zeros_like(s)
        if self.mode == 'E11': return s.clamp(0, 1)
        ph = torch.where(s >= self.th_on, torch.ones_like(s),
                         torch.where(s <= self.th_off, torch.zeros_like(s), p_prev))
        mid = .5 * (self.th_on + self.th_off)
        sur = torch.sigmoid((s - mid) / .05)
        return ph.detach() + sur - sur.detach()

    def forward(self, x, s, p):
        p = self.gate(s, p)
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x))), p


def run(m, X, Y, opt=None, epochs=2, seed=0):
    lam = 1 / m.tau_s
    s = torch.zeros(m.n); p = torch.zeros(m.n); g = torch.Generator().manual_seed(seed)
    A, trig, flips = [], [], []
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g)
        for bi, b0 in enumerate(range(0, len(X) - 64, 64)):
            idx = order[b0:b0 + 64]; yb = Y[idx]
            if (bi // BLOCK) % 2: yb = 1 - yb
            logits, p = m(X[idx], s, p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                acc = (logits.argmax(1) == yb).float().mean().item()
                s = (1 - lam) * s + lam * torch.sigmoid(m.w_s * (2 * acc - 1))
                pn = p.detach()
                flips.append(float(((pn > .5) != (p > .5)).float().mean()))
                p = pn; A.append(acc); trig.append(float(p.mean()))
            if opt is not None:
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return np.array(A), np.mean(trig), np.mean(flips) * BLOCK


if __name__ == '__main__':
    X, Y = build()
    print('data', tuple(X.shape), 'pos rate', float(Y.float().mean()))
    for mode in ['E0', 'E6']:
        for seed in range(2):
            torch.manual_seed(seed)
            m = Net(mode=mode)
            if mode == 'E6':
                with torch.no_grad():
                    _, _, _ = run(m, X[:6000], Y[:6000], None, epochs=1, seed=seed)
                    m.calib([torch.full((m.n,), .5)])
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            A, trig, fpb = run(m, X, Y, opt, epochs=2, seed=seed)
            nb = len(A) // BLOCK
            blk = [round(float(A[i*BLOCK:(i+1)*BLOCK].mean()), 2) for i in range(nb-10, nb)]
            print(f"{mode} seed{seed} train_acc {A.mean():.3f} trig {trig:.3f} "
                  f"flip/blk {fpb:.1f} alpha {m.alpha.item():+.2f}\n    {blk}")
