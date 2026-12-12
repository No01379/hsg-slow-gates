"""统一实验内核 v2：修正后的 CUSUM（带参考率 r_ref）、Page-Hinkley、Oracle 动作。

与旧脚本的关键差别（这三点正是补实验要解决的问题）：
1. 计数器默认用 c += n_t - BS*r_ref（参考率），不再是 n_t - BS*1[n_t=0]；
2. 检测只读「训练流」的批量错误数，精度在**独立的测试流**上测，杜绝记忆训练样本；
3. 数据集先划分后加噪（digits / bc / wine），MNIST 用官方 t10k。

一次 trial = 一个 64 样本的 batch；规则每 B=40 个 batch 反一次。
"""
import os, gzip, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(4)
BS, B = 64, 40
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'data')


def _idx(p):
    with gzip.open(p, 'rb') as fh:
        magic = int.from_bytes(fh.read(4), 'big'); nd = magic & 0xff
        dims = [int.from_bytes(fh.read(4), 'big') for _ in range(nd)]
        return np.frombuffer(fh.read(), dtype=np.uint8).reshape(dims)


def mnist_pair(a, b):
    Xtr = _idx(f'{DATA}/train-images-idx3-ubyte.gz').astype(np.float32).ravel() / 255.
    Ytr = _idx(f'{DATA}/train-labels-idx1-ubyte.gz').astype(np.int64)
    Xte = _idx(f'{DATA}/t10k-images-idx3-ubyte.gz').astype(np.float32).ravel() / 255.
    Yte = _idx(f'{DATA}/t10k-labels-idx1-ubyte.gz').astype(np.int64)
    n = 784
    Xtr, Xte = Xtr.reshape(-1, n), Xte.reshape(-1, n)
    mtr, mte = np.isin(Ytr, (a, b)), np.isin(Yte, (a, b))
    return (torch.from_numpy(Xtr[mtr]), torch.from_numpy((Ytr[mtr] == b).astype(np.int64)),
            torch.from_numpy(Xte[mte]), torch.from_numpy((Yte[mte] == b).astype(np.int64)))


def _augment(X, y, n_total, noise, seed):
    """只在**已划分好的**一份数据内部复制+加噪，绝不跨划分。"""
    rng = np.random.default_rng(seed)
    rep = n_total // len(X) + 1
    Xa = np.repeat(X, rep, axis=0)[:n_total] + noise * rng.standard_normal((n_total, X.shape[1])).astype(np.float32)
    ya = np.repeat(y, rep)[:n_total]
    return torch.from_numpy(Xa.astype(np.float32)), torch.from_numpy(ya.astype(np.int64))


def digits_pair(a, b, noise=0.15, n_tr=20000, n_te=4000, seed=0):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    d = load_digits(); m = np.isin(d.target, (a, b))
    X = d.data[m].astype(np.float32) / 16.; y = (d.target[m] == b).astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)  # 先划分
    Xtr, ytr = _augment(Xtr, ytr, n_tr, noise, seed)     # 再分别加噪
    Xte, yte = _augment(Xte, yte, n_te, noise, seed + 1)
    return Xtr, ytr, Xte, yte


def tabular(name, seed=0):
    from sklearn.datasets import load_breast_cancer, load_wine
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    d = load_breast_cancer() if name == 'bc' else load_wine()
    X = d.data.astype(np.float32)
    if name == 'wine':
        y = (d.target == 0).astype(np.int64); X = X[d.target != 0]; y = y[d.target != 0]
    else:
        y = d.target.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.35, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    # 样本太少，对 train/test 各自做 bootstrap 重采样凑够 batch 数；测试流只含测试样本，不混入训练样本
    rng = np.random.default_rng(1234)
    it = rng.integers(0, len(ytr), 20000); ie = rng.integers(0, len(yte), 4000)
    return (torch.from_numpy(Xtr[it]), torch.from_numpy(ytr[it]),
            torch.from_numpy(Xte[ie]), torch.from_numpy(yte[ie]))


_CIFAR = {}
def cifar_catdog(seed=0):
    import pickle
    if 'd' in _CIFAR: return _CIFAR['d']
    P = f'{DATA}/cifar-10-batches-py'
    def load(f):
        with open(os.path.join(P, f), 'rb') as fh:
            d = pickle.load(fh, encoding='bytes'); return d[b'data'], np.array(d[b'labels'])
    Xs, Ys = [], []
    for i in range(1, 6):
        x, y = load(f'data_batch_{i}'); Xs.append(x); Ys.append(y)
    Xtr = np.concatenate(Xs); ytr = np.concatenate(Ys)
    Xte, yte = load('test_batch')
    f = lambda X, y: (torch.from_numpy(X[np.isin(y, [3, 5])].reshape(-1, 3, 32, 32).astype(np.float32) / 255.),
                      torch.from_numpy((y[np.isin(y, [3, 5])] == 5).astype(np.int64)))
    _CIFAR['d'] = f(Xtr, ytr) + f(Xte, yte)
    return _CIFAR['d']


class MLP(nn.Module):
    def __init__(s, d, n=128):
        super().__init__(); s.fc1 = nn.Linear(d, n); s.fc2 = nn.Linear(n, 2); s.n = n; s.alpha = -2.0
    def forward(s, x, p): return s.fc2((1.0 + s.alpha * p) * F.relu(s.fc1(x)))


class CNN(nn.Module):
    def __init__(s, n=128):
        super().__init__(); s.c1 = nn.Conv2d(3, 32, 3, padding=1); s.c2 = nn.Conv2d(32, 64, 3, padding=1)
        s.fc1 = nn.Linear(64 * 8 * 8, n); s.fc2 = nn.Linear(n, 2); s.n = n; s.alpha = -2.0
    def forward(s, x, p):
        h = F.max_pool2d(F.relu(s.c1(x)), 2); h = F.max_pool2d(F.relu(s.c2(h)), 2)
        return s.fc2((1.0 + s.alpha * p) * F.relu(s.fc1(h.flatten(1))))


def reinit_readout(m):
    nn.init.normal_(m.fc2.weight, 0, 0.05)
    if m.fc2.bias is not None: nn.init.zeros_(m.fc2.bias)


def run(Xtr, Ytr, Xte, Yte, mode='latch', seed=0, K=5, r_ref=0.0,
        warm_epochs=2, adapt_epochs=2, lr=1e-3, net=None):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    m = net if net is not None else (CNN() if Xtr.dim() == 4 else MLP(d))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    p = torch.zeros(m.n); c = 0.0; g = torch.Generator().manual_seed(seed + 7)
    ph = ph_min = mbar = 0.0; pending_reset = False
    ntr_b, nte_b = (len(Ytr) - BS) // BS, (len(Yte) - BS) // BS

    def epoch_order(n, gen):
        return torch.randperm(n, generator=gen)

    # ---------------- warm-up（规则不变） ----------------
    for ep in range(warm_epochs):
        order = epoch_order(len(Ytr), g)
        for bi in range(ntr_b):
            idx = order[bi * BS:(bi + 1) * BS]
            logits = m(Xtr[idx], p)
            loss = F.cross_entropy(logits, Ytr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

    with torch.no_grad():
        q0 = np.mean([(m(Xte[i * BS:(i + 1) * BS], p).argmax(1) != Yte[i * BS:(i + 1) * BS]).float().mean().item()
                      for i in range(nte_b)])

    # ---------------- 适应期：规则每 B 个 batch 反转 ----------------
    A = []; rec = []; flips = 0; false_flips = 0
    for ep in range(adapt_epochs):
        order = epoch_order(len(Ytr), g)
        for bi in range(ntr_b):
            idx = order[bi * BS:(bi + 1) * BS]
            flipped = (bi // B) % 2 == 1
            yb = 1 - Ytr[idx] if flipped else Ytr[idx]
            at_bound = bi > 0 and bi % B == 0
            if at_bound:
                rec.append([])
                if mode == 'flip_oracle': p = 1.0 - p
                elif mode == 'reset_oracle': reinit_readout(m)
            if pending_reset:
                reinit_readout(m); pending_reset = False

            logits = m(Xtr[idx], p)
            loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                tr_err = int((logits.argmax(1) != yb).sum())
                fire = False
                if mode in ('latch', 'reset', 'ph', 'nosub', 'decay'):
                    if mode == 'nosub':
                        c = max(0.0, c + tr_err - (BS if tr_err == 0 else 0))
                        fire = c >= BS * K
                    elif mode == 'decay':
                        c = 0.97 * c + tr_err
                        fire = c >= BS * K
                    elif mode == 'ph':
                        mbar += 0.05 * (tr_err - mbar)
                        ph += tr_err - mbar - BS * r_ref
                        ph_min = min(ph_min, ph)
                        fire = (ph - ph_min) >= BS * K
                    else:
                        c = max(0.0, c + tr_err - BS * r_ref)
                        fire = c >= BS * K
                    if fire:
                        if rec: rec[-1].append((bi % B) or B)
                        if (p[0].item() > .5) == flipped: false_flips += 1
                        flips += 1; c = 0.0; ph = ph_min = mbar = 0.0
                        if mode in ('latch', 'ph', 'nosub', 'decay'): p = 1.0 - p
                        elif mode == 'reset': pending_reset = True

                # 精度：独立的测试流，同一规则
                tb = (bi % nte_b)
                te_logits = m(Xte[tb * BS:(tb + 1) * BS], p)
                yte = Yte[tb * BS:(tb + 1) * BS]
                if flipped: yte = 1 - yte
                A.append(float((te_logits.argmax(1) == yte).float().mean().item()))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

    A = np.array(A)
    blocks = A[:(len(A) // B) * B].reshape(-1, B).mean(1)
    trec = np.array([v[0] for v in rec if v]) if any(rec) else np.array([np.nan])
    return dict(acc=float(A.mean()), block_acc=blocks.tolist(), q0=float(q0),
                T_rec=float(np.nanmean(trec)) if len(trec) else float('nan'),
                flips=flips, false_flips=false_flips, n=len(A))
