"""补充对照：B 扫描（验证 1-K/B 的 B 依赖性）+ 修复的消融（预热/锁存 2x2）。"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T

torch.set_num_threads(4)


class Net(nn.Module):
    def __init__(self, n=64, alpha=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2)
        self.alpha = torch.tensor(alpha); self.w_s = torch.full((n,), 2.0)
        self.th_on = torch.full((n,), 0.6); self.th_off = torch.full((n,), 0.4); self.n = n

    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def run(X, Y, B, K, mode, warmup, seed, epochs=1):
    torch.manual_seed(seed)
    m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lam, p, c = 0.1, torch.zeros(m.n), 0.0
    A = []
    phases = [(0, False)] + [(1, True)] if warmup else [(1, True)]
    for phase, do_flip in phases:
        g = torch.Generator().manual_seed(seed * 10 + phase)
        order = torch.randperm(len(X), generator=g)
        for bi in range((len(X) - 64) // 64):
            idx = order[bi*64:(bi+1)*64]; yb = Y[idx]
            if do_flip and (bi // B) % 2: yb = 1 - yb
            logits = m(X[idx], p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                ok = (logits.argmax(1) == yb).float(); acc = ok.mean().item()
                if phase == 1:
                    if mode == 'latch':
                        c += int((1 - ok).sum())
                        if acc >= 0.9: c = max(0.0, c - int(ok.sum()))
                        if c >= K * 64: p = 1.0 - p; c = 0.0
                    else:
                        st = (1 - lam) * torch.where(p > 0.5, m.th_on, m.th_off) + lam * torch.sigmoid(m.w_s * (2*acc - 1))
                        on = st >= m.th_on; off = st <= m.th_off
                        p = torch.where(on, torch.ones_like(st), torch.where(off, torch.zeros_like(st), p))
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return float(np.mean(A))


if __name__ == '__main__':
    X, Y = T.build()
    print("== B 扫描（latch, 有预热, 2 种子）")
    print(f"{'B':>4s} {'K':>4s} {'实测acc':>8s} {'1-K/B':>7s}")
    for B in [20, 40, 80]:
        for K in [B//8, B//4]:
            vals = [run(X, Y, B, K, 'latch', True, s) for s in range(2)]
            print(f"{B:4d} {K:4d} {np.mean(vals):8.3f} {1-K/B:7.3f}")
    print("== 修复消融（2x2, B=40 K=5, 3 种子）")
    print(f"{'mode':>6s} {'warmup':>7s} {'acc':>6s}")
    for mode in ['leaky', 'latch']:
        for wu in [False, True]:
            vals = [run(X, Y, 40, 5, mode, wu, s) for s in range(3)]
            print(f"{mode:>6s} {str(wu):>7s} {np.mean(vals):6.3f}")
