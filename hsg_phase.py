"""相图：门控更新周期 T 对 10 类任务精度的影响。

每 T 个 batch 重采样一次 50% 掩码；T=0 表示固定不变。
预测：T 小 → 函数非平稳 → 崩塌；T 大 → 接近固定掩码的基线。
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M

torch.set_num_threads(4)


class Net(nn.Module):
    def __init__(self, n=128, a=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(784, n); self.fc2 = nn.Linear(n, 10)
        self.alpha = nn.Parameter(torch.tensor(a))

    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def run(X, Y, T, seed, epochs=2):
    torch.manual_seed(seed)
    m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 11)
    mask = (torch.rand(128, generator=g) < 0.5).float()
    A, step = [], 0
    for ep in range(epochs):
        for b in range(len(X) // 64):
            if T > 0 and step > 0 and step % T == 0:
                mask = (torch.rand(128, generator=g) < 0.5).float()
            sel = torch.randint(0, len(X), (64,), generator=g)
            logits = m(X[sel], mask); loss = F.cross_entropy(logits, Y[sel])
            with torch.no_grad():
                A.append((logits.argmax(1) == Y[sel]).float().mean().item())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            step += 1
    return float(np.mean(A[len(A)//2:]))


if __name__ == '__main__':
    Xtr, Ytr, _, _ = M.fetch()
    X = torch.from_numpy(Xtr.reshape(len(Xtr), -1))[:20000]
    Y = torch.from_numpy(Ytr)[:20000]
    NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print(f"{'T (batch)':>10s} {'acc(mean)':>10s} {'sd':>6s}")
    out = []
    for T in [1, 2, 5, 10, 20, 40, 80, 160, 0]:
        vals = [run(X, Y, T, s) for s in range(NSEED)]
        out.append((T, float(np.mean(vals)), float(np.std(vals))))
        print(f"{T:10d} {np.mean(vals):10.3f} {np.std(vals):6.3f}")
    import json
    json.dump(out, open('out/phase.json', 'w'))
