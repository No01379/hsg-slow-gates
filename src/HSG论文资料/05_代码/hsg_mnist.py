"""HSG on MNIST —— 真实单元的计时与可行性探针（torch, CPU 可跑）。

结构
  u   = ReLU(W_u x + b_u)                 快通路（稳态）
  s_t = (1-λ) s_{t-1} + λ σ(w_s · r_t)    慢通路，λ = 1/tau_s（试次为单位）
  p   : 迟滞门控，θ_on/θ_off，带 STE
  h   = (1 + α·p) ⊙ u                     增益调制
  logits = W_o h + b_o

一次"试次"= 一个 minibatch(64)。这是让算力可行的关键约定：
一 epoch = 938 试次；tau_s=10 试次 ≈ 10 个 batch。

用法
  python3 hsg_mnist.py --epochs 3 --seeds 1
  python3 hsg_mnist.py --alpha0 -0.5      # 冷启动对照
  python3 hsg_mnist.py --nogate           # E0 基线（不计时增益）
  python3 hsg_mnist.py --tsteps 25        # 估算脉冲编码的算力倍数
"""
import argparse, os, gzip, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

MIRRORS = [
    'https://ossci-datasets.s3.amazonaws.com/mnist/',
    'https://storage.googleapis.com/cvdf-datasets/mnist/',
]
FILES = ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
         't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz']


def fetch(root='data'):
    os.makedirs(root, exist_ok=True)
    # 训练集文件已完整时，直接切分，避免在弱网下反复重试
    tr_i, tr_l = os.path.join(root, FILES[0]), os.path.join(root, FILES[1])
    if os.path.exists(tr_i) and os.path.getsize(tr_i) == 9912422 and \
       os.path.exists(tr_l) and os.path.getsize(tr_l) == 28881:
        def idx(p):
            with gzip.open(p, 'rb') as fh:
                magic = int.from_bytes(fh.read(4), 'big')
                nd = magic & 0xff
                dims = [int.from_bytes(fh.read(4), 'big') for _ in range(nd)]
                buf = np.frombuffer(fh.read(), dtype=np.uint8)
                return buf.reshape(dims)
        X = idx(tr_i).astype(np.float32) / 255.
        Y = idx(tr_l).astype(np.int64)
        n_tr = 50000
        print('用训练集自身切分：50000 train / 10000 val（官方 t10k 未下载）')
        return X[:n_tr], Y[:n_tr], X[n_tr:], Y[n_tr:]
    for f in FILES:
        p = os.path.join(root, f)
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            continue
        for m in MIRRORS:
            try:
                with urllib.request.urlopen(m + f, timeout=8) as r, open(p, 'wb') as out:
                    out.write(r.read())
                break
            except Exception as e:
                print(f'  mirror failed {m}: {repr(e)[:80]}')
        else:
            return None
    def idx(p):
        with gzip.open(p, 'rb') as fh:
            magic = int.from_bytes(fh.read(4), 'big')
            nd = magic & 0xff
            dims = [int.from_bytes(fh.read(4), 'big') for _ in range(nd)]
            buf = np.frombuffer(fh.read(), dtype=np.uint8)
            return buf.reshape(dims)
    Xtr = idx(os.path.join(root, FILES[0])).astype(np.float32) / 255.
    Ytr = idx(os.path.join(root, FILES[1])).astype(np.int64)
    Xte = idx(os.path.join(root, FILES[2])).astype(np.float32) / 255.
    Yte = idx(os.path.join(root, FILES[3])).astype(np.int64)
    return Xtr, Ytr, Xte, Yte


class HSGNet(nn.Module):
    def __init__(self, d_in=784, n=128, d_out=10, alpha0=-2.0, tau_s=10.0,
                 th_on=0.55, th_off=0.45, use_gate=True, w_s0=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_in, n)
        self.fc2 = nn.Linear(n, d_out)
        self.w_s = nn.Parameter(torch.zeros(n) + w_s0)
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        self.a1 = nn.Parameter(torch.tensor(0.0))
        self.a2 = nn.Parameter(torch.tensor(-2.0))
        self.twoalpha = getattr(self, 'twoalpha', False)
        self.tau_s = tau_s
        self.th_on, self.th_off = th_on, th_off
        self.use_gate = use_gate
        self.n = n

    def init_state(self, bs):
        return torch.zeros(self.n), torch.zeros(self.n)

    def gate(self, s, p_prev):
        on = s >= self.th_on
        off = s <= self.th_off
        p_hard = torch.where(on, torch.ones_like(s),
                             torch.where(off, torch.zeros_like(s), p_prev))
        # STE: 前向硬阈值，反向走中点处的 sigmoid 代理
        mid = 0.5 * (self.th_on + self.th_off)
        sur = torch.sigmoid((s - mid) / 0.05)
        return p_hard.detach() + sur - sur.detach()

    def forward(self, x, s, p_prev, tsteps=1):
        p = self.gate(s, p_prev) if self.use_gate else torch.zeros(self.n)
        u = F.relu(self.fc1(x))
        h = ((1.0 + self.a1 * (1 - p) + self.a2 * p) if self.twoalpha
             else (1.0 + self.alpha * p)) * u
        logits = self.fc2(h)
        for _ in range(tsteps - 1):   # 仅用于估算脉冲编码的算力倍数
            u = F.relu(self.fc1(x))
            h = ((1.0 + self.a1 * (1 - p) + self.a2 * p) if self.twoalpha
                 else (1.0 + self.alpha * p)) * u
            logits = self.fc2(h)
        return logits, p


def run_epoch(model, X, Y, opt, K=10, train=True, tsteps=1):
    lam = 1.0 / model.tau_s
    s, p_prev = model.init_state(64)
    order = torch.randperm(len(X)) if train else torch.arange(len(X))
    tot_loss, correct, n, trig, alphas, wsum = 0.0, 0, 0, 0.0, [], 0.0
    t0 = time.time()
    nwin = 0
    for w0 in range(0, len(X), 64 * K):
        s = s.detach(); p_prev = p_prev.detach()
        if train:
            opt.zero_grad()
        loss_sum = 0.0
        for t in range(K):
            i0 = w0 + t * 64
            if i0 >= len(X):
                break
            xb = X[order[i0:i0 + 64]]; yb = Y[order[i0:i0 + 64]]
            logits, p = model(xb, s, p_prev, tsteps=tsteps)
            loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                pred = logits.argmax(1)
                acc = (pred == yb).float().mean().item()
                r = 2.0 * acc - 1.0            # 试次级奖惩代理 ∈ [-1,1]
                s = (1 - lam) * s + lam * torch.sigmoid(model.w_s * r)
                p_prev = p.detach()
                trig += p.mean().item(); nwin += 1
            loss_sum = loss_sum + loss
            tot_loss += loss.item(); correct += int((pred == yb).sum()); n += len(yb)
        if train:
            loss_sum.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return tot_loss / max(nwin, 1), correct / max(n, 1), trig / max(nwin, 1), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--alpha0', type=float, default=-2.0)
    ap.add_argument('--tau_s', type=float, default=10.0)
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--tsteps', type=int, default=1)
    ap.add_argument('--nogate', action='store_true')
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--noise', type=float, default=1.6)
    ap.add_argument('--w_s0', type=float, default=0.0)
    ap.add_argument('--twoalpha', action='store_true')
    ap.add_argument('--lr', type=float, default=1e-3)
    args = ap.parse_args()

    got = None if args.synthetic else fetch()
    if got is None:
        print('MNIST 不可达 -> 用同形状的合成数据计时（精度无意义，只测算力）')
        g = torch.Generator().manual_seed(0)
        prot = torch.randn(10, 784, generator=g)
        def synth(n):
            y = torch.randint(0, 10, (n,), generator=g)
            x = prot[y] + args.noise * torch.randn(n, 784, generator=g)
            return x, y
        Xtr_t, Ytr_t = synth(60000); Xte_t, Yte_t = synth(10000)
    else:
        Xtr, Ytr, Xte, Yte = got
        Xtr_t = torch.from_numpy(Xtr.reshape(len(Xtr), -1))
        Ytr_t = torch.from_numpy(Ytr)
        Xte_t = torch.from_numpy(Xte.reshape(len(Xte), -1))
        Yte_t = torch.from_numpy(Yte)
    print(f'data: train {tuple(Xtr_t.shape)} test {tuple(Xte_t.shape)}')

    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model = HSGNet(n=args.n, alpha0=args.alpha0, tau_s=args.tau_s,
                       use_gate=not args.nogate, w_s0=args.w_s0)
        model.twoalpha = args.twoalpha
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        t_all = 0.0
        for ep in range(args.epochs):
            trl, tra, trg, dt = run_epoch(model, Xtr_t, Ytr_t, opt, K=args.K,
                                          train=True, tsteps=args.tsteps)
            t_all += dt
            te, ta, _, _ = run_epoch(model, Xte_t, Yte_t, None, K=args.K,
                                     train=False, tsteps=args.tsteps)
            print(f'seed{seed} ep{ep}: train_loss {trl:.3f} train_acc {tra:.3f} '
                  f'test_acc {ta:.3f} trig {trg:.3f} a1 {model.a1.item():+.2f} a2 {model.a2.item():+.2f} '
                  f'w_s|{model.w_s.abs().mean().item():.3f}| {dt:.1f}s')
        print(f'seed{seed} total {t_all:.1f}s')


if __name__ == '__main__':
    main()
