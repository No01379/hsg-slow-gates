"""计数器型锁存 vs 漏积分：验证"改掉漏积分就能锁住状态"。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T

torch.set_num_threads(4)
BLOCK = 40


class Net(nn.Module):
    def __init__(self, n=64, mode='latch', K=5, alpha=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2)
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.mode, self.n, self.K = mode, n, K

    def forward(self, x, p):
        u = F.relu(self.fc1(x))
        return self.fc2((1.0 + self.alpha * p) * u)


def run(m, X, Y, opt, epochs=2, seed=0):
    p = torch.zeros(m.n); c = 0.0; g = torch.Generator().manual_seed(seed)
    A, flips = [], []
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g)
        for bi, b0 in enumerate(range(0, len(X) - 64, 64)):
            idx = order[b0:b0 + 64]; yb = Y[idx]
            if (bi // BLOCK) % 2: yb = 1 - yb
            logits = m(X[idx], p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                acc = (logits.argmax(1) == yb).float().mean().item()
                if acc < 0.9:            # 出错：累加
                    c += 1
                else:                     # 正确：缓慢衰减，但不复位 p
                    c = max(0.0, c - 1.0)
                if c >= m.K:              # 积分到阈值 → 点火翻一次
                    p = 1.0 - p; c = 0.0
                A.append(acc); flips.append(1 if c == 0 else 0)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return np.array(A), p


if __name__ == '__main__':
    X, Y = T.build()
    print(f"{'mode':10s} {'seed':>4s} {'acc':>6s} {'p':>5s}  后12block")
    for mode in ['latch']:
        for seed in range(2):
            torch.manual_seed(seed)
            m = Net(mode=mode)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            A, p = run(m, X, Y, opt, epochs=2, seed=seed)
            nb = len(A) // BLOCK
            blk = [round(float(A[i*BLOCK:(i+1)*BLOCK].mean()), 2) for i in range(nb-12, nb)]
            print(f"{mode:10s} {seed:4d} {A.mean():6.3f} {float(p.mean()):5.2f}  {blk}")
