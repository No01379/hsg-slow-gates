"""CIFAR：检测器看到的到底是哪个错误率？

计数器读的是**训练流**的批量错误数，而论文报的 q0=0.215 是**测试集**错误率。
这里把两者分开测：warm-up 结束时的 train/test 误差，以及切换后失配段的 train/test 误差。
这决定了参考率的可行区间 (q0_train, q_train)，也决定 r_ref=0.35 是否可行。
"""
import numpy as np, torch, torch.nn.functional as F
import hsg_v2 as H

torch.set_num_threads(4)
BS, B = 64, 40


def main(seed=0, warm=6, adapt=2):
    Xtr, Ytr, Xte, Yte = H.cifar_catdog()
    torch.manual_seed(seed)
    m = H.CNN(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    p = torch.zeros(m.n); g = torch.Generator().manual_seed(seed + 7)
    ntr = (len(Ytr) - BS) // BS
    for ep in range(warm):
        order = torch.randperm(len(Ytr), generator=g)
        for bi in range(ntr):
            idx = order[bi * BS:(bi + 1) * BS]
            loss = F.cross_entropy(m(Xtr[idx], p), Ytr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

    def err(X, Y):
        with torch.no_grad():
            return float((m(X, p).argmax(1) != Y).float().mean())
    q0_tr, q0_te = err(Xtr, Ytr), err(Xte, Yte)
    print(f'warm-up 后：train err {q0_tr:.3f} | test err {q0_te:.3f}')

    tr_err = {0: [], 1: []}; te_err = {0: [], 1: []}
    nte = (len(Yte) - BS) // BS
    for ep in range(adapt):
        order = torch.randperm(len(Ytr), generator=g)
        for bi in range(ntr):
            idx = order[bi * BS:(bi + 1) * BS]
            flip = (bi // B) % 2 == 1
            yb = 1 - Ytr[idx] if flip else Ytr[idx]
            logits = m(Xtr[idx], p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                tr_err[int(flip)].append(float((logits.argmax(1) != yb).float().mean()))
                tb = bi % nte
                te = m(Xte[tb * BS:(tb + 1) * BS], p)
                yte = Yte[tb * BS:(tb + 1) * BS]
                te_err[int(flip)].append(float((te.argmax(1) != yte).float().mean()))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    q_tr, q_te = np.mean(tr_err[1]), np.mean(te_err[1])
    print(f'失配段平均：train err {q_tr:.3f} | test err {q_te:.3f}')
    print(f'检测器可见的可行参考率区间：({q0_tr:.3f}, {q_tr:.3f})')
    for r in (0.18, 0.25, 0.32, 0.35):
        T = 5 / (q_tr - r) if r < q_tr else float('inf')
        print(f'  r_ref={r:.2f}: 预测 T_rec={T:5.1f}  → {"可用" if T < B else "检测不到（永不翻转）"}')


if __name__ == '__main__':
    main()
