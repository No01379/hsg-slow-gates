"""零假设计数器检验：规则**不发生任何切换**，只数虚警。

用途：验证参考率的下界 r_ref >= q0 + K/B（等价于：一个 block 内的零漂移期望
B*(r_ref-q0)*M 不超过阈值 K*M）。低于它时，对齐段的随机游走会在一个 block 内
反复撞线，这就是 CIFAR 上 0.608 的来源。
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_v2 as H

torch.set_num_threads(4)
BS, B, K, EPOCHS = 64, 40, 5, 10


def null_run(Xtr, Ytr, Xte, Yte, r_ref, seed=0, warm=2):
    torch.manual_seed(seed)
    m = H.MLP(Xtr.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    p = torch.zeros(m.n); c = 0.0; g = torch.Generator().manual_seed(seed + 7)
    for ep in range(warm):
        order = torch.randperm(len(Ytr), generator=g)
        for bi in range((len(Ytr) - BS) // BS):
            idx = order[bi * BS:(bi + 1) * BS]
            loss = F.cross_entropy(m(Xtr[idx], p), Ytr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    fires = 0; batches = 0
    for ep in range(EPOCHS):
        order = torch.randperm(len(Ytr), generator=g)
        for bi in range((len(Ytr) - BS) // BS):
            idx = order[bi * BS:(bi + 1) * BS]
            loss = F.cross_entropy(m(Xtr[idx], p), Ytr[idx])
            with torch.no_grad():
                n = int((m(Xtr[idx], p).argmax(1) != Ytr[idx]).sum())
                c = max(0.0, c + n - BS * r_ref)
                if c >= BS * K:
                    fires += 1; c = 0.0; p = 1.0 - p
            batches += 1
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return fires, batches


if __name__ == '__main__':
    Xtr, Ytr, Xte, Yte = H.mnist_pair(3, 8)
    q0 = 0.019
    rule = q0 + K / B
    print(f'MNIST 3v8 无切换：q0≈{q0:.3f}, K={K}, B={B} -> 下界 r_ref >= {rule:.3f}')
    print('| r_ref | 虚警/批次 | 虚警/100块 | 判定 |')
    print('|---|---|---|---|')
    for r in [0.02, 0.05, 0.08, 0.11, 0.14, 0.20, 0.35]:
        tot_f = tot_b = 0
        for s in range(2):
            f, b = null_run(Xtr, Ytr, Xte, Yte, r, seed=s)
            tot_f += f; tot_b += b
        print(f'| {r:.2f} | {tot_f}/{tot_b} | {100 * tot_f / (tot_b / B):.1f} | '
              f'{"安全" if tot_f <= 2 else "虚警过多"} |', flush=True)
