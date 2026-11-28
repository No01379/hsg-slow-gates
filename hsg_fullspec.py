"""完整规格复跑：逐通道可学 θ、可学 w_s、试次级 r。

对照四格：{漏积分, 锁存} × {batch 级 r, 试次(样本)级 r}
任务：digits 3 vs 8，规则每 40 batch 反转，静态预热 1 epoch。
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T

torch.set_num_threads(4)
BLOCK = 40


class Net(nn.Module):
    def __init__(self, n=64, alpha=-2.0, tau_s=10.0):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2)
        self.w_s = nn.Parameter(torch.zeros(n) + 2.0)
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.theta_on = nn.Parameter(torch.full((n,), 0.6))
        self.theta_off = nn.Parameter(torch.full((n,), 0.4))
        self.n, self.tau_s = n, tau_s

    def gate(self, s, p_prev):
        on = s >= self.theta_on
        off = s <= self.theta_off
        ph = torch.where(on, torch.ones_like(s),
                         torch.where(off, torch.zeros_like(s), p_prev))
        mid = 0.5 * (self.theta_on + self.theta_off)
        sur = torch.sigmoid((s - mid) / 0.05)
        return ph.detach() + sur - sur.detach()

    def forward(self, x, s, p_prev):
        p = self.gate(s, p_prev)
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x))), p


def run(X, Y, r_mode, latch, K=320, seed=0, tau_s=10.0):
    torch.manual_seed(seed)
    m = Net(tau_s=tau_s); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lam = 1.0 / tau_s
    s = torch.full((m.n,), 0.5); p = torch.zeros(m.n); c = 0.0
    A = []
    for phase in range(2):
        g = torch.Generator().manual_seed(seed * 10 + phase)
        order = torch.randperm(len(X), generator=g)
        for bi, b0 in enumerate(range(0, len(X) - 64, 64)):
            idx = order[b0:b0 + 64]; yb = Y[idx]
            if phase == 1 and (bi // BLOCK) % 2: yb = 1 - yb
            # 用当前 p（锁存模式）或由 s 算出的 p（漏积分模式）
            if latch:
                pp = p
                logits = m.fc2((1.0 + m.alpha * pp) * F.relu(m.fc1(X[idx])))
            else:
                logits, pp = m(X[idx], s, p)
            loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                ok = (logits.argmax(1) == yb).float()
                acc = ok.mean().item()
                if latch:
                    errs = int((1 - ok).sum().item())
                    c = c + errs
                    if acc >= 0.9: c = max(0.0, c - int(ok.sum().item()))
                    if c >= K: p = 1.0 - p; c = 0.0
                else:
                    if r_mode == 'batch':
                        s = (1 - lam) * s + lam * torch.sigmoid(m.w_s * (2 * acc - 1))
                    else:                      # 试次级：逐样本更新 64 次
                        rr = ok * 2 - 1
                        for rv in rr:
                            s = (1 - lam) * s + lam * torch.sigmoid(m.w_s * rv)
                    p = pp.detach()
                if phase == 1: A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return np.array(A)


if __name__ == '__main__':
    NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    X, Y = T.build()
    print(f"{'mode':16s} {'seed':>4s} {'acc':>6s}  后10block")
    for latch in [False, True]:
        for r_mode in ['batch', 'sample']:
            if latch and r_mode == 'sample':   # 锁存的计数器同样按样本计
                pass
            for seed in range(NSEED):
                A = run(X, Y, r_mode, latch, seed=seed)
                nb = len(A) // BLOCK
                blk = [round(float(A[i*BLOCK:(i+1)*BLOCK].mean()), 2) for i in range(nb-10, nb)]
                tag = ('latch' if latch else 'leaky') + '/' + r_mode
                print(f"{tag:16s} {seed:4d} {A.mean():6.3f}  {blk}")
