"""K 扫描：验证「恢复步数 = 计数器阈值 K」以及「精度 = 1 - K/block」。

流程：阶段1 静态规则预热（门控关）→ 阶段2 规则每 block 翻转 + 计数器锁存。
指标：切换后恢复到 0.9 所需 batch 数、block 平均精度、每 block 翻转次数。
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T

torch.set_num_threads(4)
BLOCK = 40


class Net(nn.Module):
    def __init__(self, n=64, alpha=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2)
        self.alpha = nn.Parameter(torch.tensor(alpha)); self.n = n

    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def stage(m, X, Y, flips, latch_K, seed, epochs=1):
    p = torch.zeros(m.n); c = 0.0
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    acc_hist, block_acc, flips_per_block = [], [], []
    cur_block, cur_flips, prev_p = [], 0, p.clone()
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g)
        for bi, b0 in enumerate(range(0, len(X) - 64, 64)):
            idx = order[b0:b0 + 64]; yb = Y[idx]
            if flips and (bi // BLOCK) % 2: yb = 1 - yb
            logits = m(X[idx], p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                acc = (logits.argmax(1) == yb).float().mean().item()
                if latch_K:
                    c = c + 1 if acc < 0.9 else max(0.0, c - 1.0)
                    if c >= latch_K:
                        p = 1.0 - p; c = 0.0
                cur_flips += int((p != prev_p).any().item()); prev_p = p.clone()
                acc_hist.append(acc); cur_block.append(acc)
                if len(cur_block) == BLOCK:
                    block_acc.append(float(np.mean(cur_block)))
                    flips_per_block.append(cur_flips)
                    cur_block, cur_flips = [], 0
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return np.array(acc_hist), np.array(block_acc), np.array(flips_per_block)


def recovery(acc, block=BLOCK, win=3, thr=0.9):
    """每个 block 从起点算，连续 win 个 batch 均值首次 >= thr 的位置"""
    recs = []
    nb = len(acc) // block
    for k in range(1, nb):
        seg = acc[k*block:(k+1)*block]
        hit = block
        for i in range(0, len(seg) - win + 1):
            if seg[i:i+win].mean() >= thr:
                hit = i; break
        recs.append(hit)
    return recs


if __name__ == '__main__':
    import sys
    NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    X, Y = T.build()
    print(f"{'K':>3s} {'seed':>4s} {'acc':>6s} {'rec':>5s} {'1-K/40':>7s} {'flip/blk':>8s}")
    rows = []
    for K in [2, 3, 5, 8, 10, 16, 20]:
        for seed in range(NSEED):
            torch.manual_seed(seed)
            m = Net()
            stage(m, X, Y, flips=False, latch_K=0, seed=seed)          # 静态预热
            acc, blk, fpb = stage(m, X, Y, flips=True, latch_K=K, seed=seed)
            rec = recovery(acc)
            rows.append((K, seed, float(acc.mean()), float(np.mean(rec)), float(np.mean(fpb))))
            print(f"{K:3d} {seed:4d} {acc.mean():6.3f} {np.mean(rec):5.1f} "
                  f"{1-K/BLOCK:7.3f} {np.mean(fpb):8.2f}")
    import csv
    with open('out/ksweep.csv', 'w') as f:
        w = csv.writer(f); w.writerow(['K','seed','acc','recovery','flips_per_block'])
        w.writerows(rows)
    print('saved out/ksweep.csv')
