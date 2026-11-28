"""2x2 矩阵：{均匀, 异质} × {二分类切换, 10 类静态}，同一套锁存协议。

均匀 = 门控对全部通道同时翻转；异质 = 只在固定的随机一半通道上翻转。
两者唯一的差别是掩码 M，其余（数据、预热、锁存、K、α）完全相同。
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T
import hsg_mnist as M

torch.set_num_threads(4)
BLOCK = 40
K = 5


class Net(nn.Module):
    def __init__(self, d_in, d_out, n=64, alpha=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(d_in, n); self.fc2 = nn.Linear(n, d_out)
        self.alpha = nn.Parameter(torch.tensor(alpha)); self.n = n

    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def run(X, Y, mask, flips, seed, epochs_pre=1, epochs_run=1):
    torch.manual_seed(seed)
    m = Net(X.shape[1], int(Y.max()) + 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    p = torch.zeros(m.n); c = 0.0
    accs = []
    for phase in range(2):
        use_flips = flips if phase == 1 else False
        for ep in range(epochs_pre if phase == 0 else epochs_run):
            g = torch.Generator().manual_seed(seed * 100 + phase * 10 + ep)
            order = torch.randperm(len(X), generator=g)
            for bi, b0 in enumerate(range(0, len(X) - 64, 64)):
                idx = order[b0:b0 + 64]; yb = Y[idx]
                if use_flips and (bi // BLOCK) % 2: yb = 1 - yb
                logits = m(X[idx], p); loss = F.cross_entropy(logits, yb)
                with torch.no_grad():
                    acc = (logits.argmax(1) == yb).float().mean().item()
                    if phase == 1:
                        c = c + 1 if acc < 0.9 else max(0.0, c - 1.0)
                        if c >= K:
                            p = torch.where(mask > 0, 1.0 - p, p); c = 0.0
                        accs.append(acc)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return np.array(accs)


if __name__ == '__main__':
    NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    # 任务 A：二分类切换（digits 3 vs 8）
    Xa, Ya = T.build()
    # 任务 B：10 类静态（MNIST）
    Xb, Yb, _, _ = M.fetch()
    Xb = torch.from_numpy(Xb.reshape(len(Xb), -1))[:20000]; Yb = torch.from_numpy(Yb)[:20000]

    tasks = [('binary-switch', Xa, Ya, True), ('10class-static', Xb, Yb, False)]
    print(f"{'task':15s} {'gate':14s} {'seed':>4s} {'acc':>6s} {'后半acc':>8s}")
    for tname, X, Y, flips in tasks:
        for gname, frac in [('uniform', 1.0), ('hetero-50%', 0.5)]:
            for seed in range(NSEED):
                gen = torch.Generator().manual_seed(seed + 7)
                mask = (torch.rand(X.shape[1] and 64, generator=gen) < frac).float()
                if frac == 1.0: mask = torch.ones(64)
                A = run(X, Y, mask, flips, seed)
                print(f"{tname:15s} {gname:14s} {seed:4d} {A.mean():6.3f} "
                      f"{A[len(A)//2:].mean():8.3f}")
