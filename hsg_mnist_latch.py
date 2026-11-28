"""MNIST（10 类）+ 计数器锁存：验证"没有整体反号对称时，门控照样崩"。

三种 p 状态：
  off   : p 恒为 0（基线）
  on    : p 恒为 1（强制反转）
  latch : 出错累计 K 次翻一次，成功后只衰减不复位
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M

torch.set_num_threads(4)


class Net(nn.Module):
    def __init__(self, n=128, alpha=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(784, n); self.fc2 = nn.Linear(n, 10)
        self.alpha = nn.Parameter(torch.tensor(alpha)); self.n = n

    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def run(X, Y, mode, K=5, epochs=5, seed=0):
    torch.manual_seed(seed)
    m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    p = torch.zeros(m.n) if mode != 'on' else torch.ones(m.n)
    c = 0.0; accs, trig = [], []
    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed * 100 + ep)
        order = torch.randperm(len(X), generator=g)
        for b0 in range(0, len(X) - 64, 64):
            idx = order[b0:b0 + 64]
            logits = m(X[idx], p); loss = F.cross_entropy(logits, Y[idx])
            with torch.no_grad():
                acc = (logits.argmax(1) == Y[idx]).float().mean().item()
                if mode == 'latch':
                    c = c + 1 if acc < 0.9 else max(0.0, c - 1.0)
                    if c >= K:
                        p = 1.0 - p; c = 0.0
                accs.append(acc); trig.append(float(p.mean()))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    te = []
    with torch.no_grad():
        for b0 in range(0, len(X), 256):
            pass
    return np.array(accs), float(np.mean(trig))


if __name__ == '__main__':
    got = M.fetch()
    Xtr, Ytr, Xte, Yte = got
    Xtr = torch.from_numpy(Xtr.reshape(len(Xtr), -1)); Ytr = torch.from_numpy(Ytr)
    Xte = torch.from_numpy(Xte.reshape(len(Xte), -1)); Yte = torch.from_numpy(Yte)
    print(f"{'mode':6s} {'seed':>4s} {'train_acc':>9s} {'trig':>6s}")
    for mode in ['off', 'on', 'latch']:
        for seed in range(2):
            A, trig = run(Xtr, Ytr, mode, seed=seed)
            print(f"{mode:6s} {seed:4d} {A.mean():9.3f} {trig:6.3f}")
