"""两个 α：a1 管静态（p=0 时的微增益），a2 管切换（p=1 时的反转增益）。

h = (1 + a1*(1-p) + a2*p) * u
  p=0 时只有 a1 有梯度，p=1 时只有 a2 有梯度 —— 两个 regime 的梯度不再打架。
a2 初值 −2（反转），a1 初值 0（不动静态表征）。
另测 w_s 符号：w_s>0 时"做对"把 p 推到 1（极性反了）；w_s<0 时"出错"才推 p 到 1。
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

torch.set_num_threads(4)
BLOCK = 40


def build(n_total=60000, noise=0.15, seed=0):
    d = load_digits(); m = np.isin(d.target, [3, 8])
    X = d.data[m].astype(np.float32) / 16.0
    y = (d.target[m] == 8).astype(np.int64)
    rng = np.random.default_rng(seed)
    rep = n_total // len(X) + 1
    Xa = np.repeat(X, rep, axis=0)[:n_total]
    ya = np.repeat(y, rep)[:n_total]
    Xa = Xa + noise * rng.standard_normal(Xa.shape).astype(np.float32)
    return torch.from_numpy(Xa), torch.from_numpy(ya)


class Net(nn.Module):
    def __init__(self, n=64, mode='two', w_s0=2.0, tau_s=10.0):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2)
        self.w_s = nn.Parameter(torch.full((n,), w_s0))
        self.a1 = nn.Parameter(torch.tensor(0.0))
        self.a2 = nn.Parameter(torch.tensor(-2.0))
        self.tau_s, self.mode, self.n = tau_s, mode, n
        self.th_on, self.th_off = torch.tensor(0.6), torch.tensor(0.4)

    def gate(self, s, p_prev):
        if self.mode == 'one':      # 单 α（旧）
            ph = torch.where(s >= self.th_on, torch.ones_like(s),
                             torch.where(s <= self.th_off, torch.zeros_like(s), p_prev))
            mid = .5 * (self.th_on + self.th_off)
            sur = torch.sigmoid((s - mid) / .05)
            return ph.detach() + sur - sur.detach()
        ph = torch.where(s >= self.th_on, torch.ones_like(s),
                         torch.where(s <= self.th_off, torch.zeros_like(s), p_prev))
        mid = .5 * (self.th_on + self.th_off)
        sur = torch.sigmoid((s - mid) / .05)
        return ph.detach() + sur - sur.detach()

    def forward(self, x, s, p):
        p = self.gate(s, p)
        u = F.relu(self.fc1(x))
        if self.mode == 'one':
            h = (1.0 + self.a2 * p) * u
        else:
            h = (1.0 + self.a1 * (1 - p) + self.a2 * p) * u
        return self.fc2(h), p


def run(m, X, Y, opt, epochs=2, seed=0):
    lam = 1 / m.tau_s
    s = torch.zeros(m.n); p = torch.zeros(m.n); g = torch.Generator().manual_seed(seed)
    A, trig = [], []
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g)
        for bi, b0 in enumerate(range(0, len(X) - 64, 64)):
            idx = order[b0:b0 + 64]; yb = Y[idx]
            if (bi // BLOCK) % 2: yb = 1 - yb
            logits, p = m(X[idx], s, p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                acc = (logits.argmax(1) == yb).float().mean().item()
                s = (1 - lam) * s + lam * torch.sigmoid(m.w_s * (2 * acc - 1))
                p = p.detach(); A.append(acc); trig.append(float(p.mean()))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return np.array(A), float(np.mean(trig))


if __name__ == '__main__':
    X, Y = build()
    print(f"{'variant':22s} {'seed':>4s} {'acc':>6s} {'trig':>6s} {'a1':>6s} {'a2':>6s}  后8block")
    for tag, mode, w in [('单α, w_s=+2', 'one', 2.0), ('两α, w_s=+2', 'two', 2.0),
                         ('两α, w_s=−2', 'two', -2.0), ('单α, w_s=−2', 'one', -2.0)]:
        for seed in range(2):
            torch.manual_seed(seed)
            m = Net(mode=mode, w_s0=w)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            A, trig = run(m, X, Y, opt, epochs=2, seed=seed)
            nb = len(A) // BLOCK
            blk = [round(float(A[i*BLOCK:(i+1)*BLOCK].mean()), 2) for i in range(nb-8, nb)]
            print(f"{tag:22s} {seed:4d} {A.mean():6.3f} {trig:6.3f} "
                  f"{m.a1.item():+6.2f} {m.a2.item():+6.2f}  {blk}")
