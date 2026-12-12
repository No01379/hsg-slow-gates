#!/usr/bin/env python3
"""可移植的放大量实验脚本（PC / 服务器）。

用法：
  python3 scale_run.py --data mnist38 --n 512 --seeds 5 --device cuda
  python3 scale_run.py --data mnist10 --n 512 --seeds 3 --epochs 20

依赖：torch, numpy, scikit-learn（仅 digits 任务需要）；MNIST 用 data/ 下的 idx 文件。

输出：每个配置的精度（mean ± sd），以及 K=5 时的恢复轨迹；结果写入 scale_results.csv。
"""
import argparse, csv, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

B = 40  # 每个规则阶段的 batch 数


# ---------------- 数据 ----------------
def load_mnist(root='data'):
    import gzip
    def idx(p):
        with gzip.open(p, 'rb') as fh:
            magic = int.from_bytes(fh.read(4), 'big'); nd = magic & 0xff
            dims = [int.from_bytes(fh.read(4), 'big') for _ in range(nd)]
            return np.frombuffer(fh.read(), dtype=np.uint8).reshape(dims)
    X = idx(os.path.join(root, 'train-images-idx3-ubyte.gz')).astype(np.float32) / 255.
    Y = idx(os.path.join(root, 'train-labels-idx1-ubyte.gz')).astype(np.int64)
    return X, Y


def build(data, seed=0):
    """返回 (X, Y)，X 为 [N, d] 的 float32 tensor。"""
    if data == 'mnist38':
        X, Y = load_mnist()
        m = np.isin(Y, (3, 8))
        return (torch.from_numpy(np.ascontiguousarray(X[m].reshape(m.sum(), -1))),
                torch.from_numpy((Y[m] == 8).astype(np.int64)))
    if data == 'mnist10':
        X, Y = load_mnist()
        n = 50000
        return (torch.from_numpy(np.ascontiguousarray(X[:n].reshape(n, -1))),
                torch.from_numpy(Y[:n]))
    if data == 'digits38':
        from sklearn.datasets import load_digits
        d = load_digits(); m = np.isin(d.target, (3, 8))
        X = d.data[m].astype(np.float32) / 16.
        y = (d.target[m] == 8).astype(np.int64)
        rng = np.random.default_rng(seed); rep = 60000 // len(X) + 1
        Xa = np.repeat(X, rep, 0)[:60000]; ya = np.repeat(y, rep)[:60000]
        Xa = Xa + 0.15 * rng.standard_normal(Xa.shape).astype(np.float32)
        return torch.from_numpy(Xa), torch.from_numpy(ya)
    raise ValueError(data)


# ---------------- 模型 ----------------
class Net(nn.Module):
    def __init__(self, d_in, n_out, hidden):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, n_out)
        self.hidden = hidden
        self.alpha = -2.0

    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def run(model, X, Y, mode, seed, K=5, binary=True, prof=False):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    p = torch.zeros(model.hidden, device=X.device)
    c = 0.0; A = []; pos = [[] for _ in range(B)]
    g = torch.Generator(device='cpu').manual_seed(seed * 10)
    for phase in range(2):
        order = torch.randperm(len(X), generator=g)
        for bi in range((len(X) - 64) // 64):
            idx = order[bi * 64:(bi + 1) * 64]
            yb = Y[idx].clone()
            if phase == 1 and binary and (bi // B) % 2:
                yb = 1 - yb
            logits = model(X[idx], p)
            loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                ok = (logits.argmax(1) == yb).float(); acc = ok.mean().item()
                if phase == 1:
                    if mode == 'latch':
                        e = int((1 - ok).sum())
                        c = max(0.0, c + e - (64 if e == 0 else 0))
                        if c >= K * 64:
                            p = 1.0 - p; c = 0.0
                    A.append(acc)
                    if prof:
                        pos[bi % B].append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    out = float(np.mean(A))
    if prof:
        return out, [float(np.mean(v)) if v else float('nan') for v in pos]
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='mnist38', choices=['mnist38', 'mnist10', 'digits38'])
    ap.add_argument('--n', type=int, default=128, help='hidden width')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=1, help='每个阶段重复的 epoch 数')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default='scale_results.csv')
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    X, Y = build(args.data)
    X = X.to(dev); Y = Y.to(dev)
    n_out = 10 if args.data == 'mnist10' else 2
    binary = args.data != 'mnist10'
    print(f'data={args.data}  N={len(X)}  d={X.shape[1]}  hidden={args.n}  device={dev}')

    rows = []
    for mode in ['none', 'latch']:
        accs = []
        for s in range(args.seeds):
            torch.manual_seed(s)
            m = Net(X.shape[1], n_out, args.n).to(dev)
            a = run(m, X, Y, mode, s, binary=binary)
            accs.append(a)
            print(f'  {mode:6s} seed{s}: {a:.4f}')
        accs = np.array(accs)
        print(f'  {mode:6s} mean {accs.mean():.4f}  sd {accs.std(ddof=1):.4f}')
        rows.append([args.data, args.n, mode, accs.mean(), accs.std(ddof=1), args.seeds])

    new = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['data', 'hidden', 'gate', 'mean_acc', 'sd', 'seeds'])
        w.writerows(rows)
    print('written to', args.out)
