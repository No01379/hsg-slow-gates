"""T3-lite：规则反转任务上 HSG vs 连续门控 vs 无门控（E6 / E11 / E0）。

任务：二分类（两个原型 + 噪声），规则每 40 个 batch 反转一次（y -> 1-y）。
      规则反转 = 复用同一组特征、反转读出，正好是 H1 的"优势段"。
单元：u = ReLU(W_u x + b_u);  s = (1-λ)s + λσ(w_s·r);  p 由门控给出;
      logits = W_o ((1+αp)⊙u) + b_o
三种门控：E6 迟滞（θ 由预热标定）; E11 p=s 连续; E0 无门控。

用法：python3 hsg_switch.py --epochs 3 --seeds 3
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
BLOCK = 40          # 每 40 个 batch 反转一次规则


def synth(n, seed, noise=2.5):
    g = torch.Generator().manual_seed(seed)
    prot = torch.randn(2, 784, generator=g)
    y = torch.randint(0, 2, (n,), generator=g)
    x = prot[y] + noise * torch.randn(n, 784, generator=g)
    return x, y


class Net(nn.Module):
    def __init__(self, n=128, mode='E6', alpha0=-2.0, tau_s=10.0, w_s0=2.0,
                 tau_fast=2.0, tau_slow=50.0):
        super().__init__()
        self.fc1 = nn.Linear(784, n)
        self.fc2 = nn.Linear(n, 2)
        self.w_s = nn.Parameter(torch.full((n,), w_s0))
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        self.tau_s, self.mode, self.n = tau_s, mode, n
        self.tau_fast, self.tau_slow = tau_fast, tau_slow
        self.th_on = torch.tensor(0.55)
        self.th_off = torch.tensor(0.45)

    def calibrate(self, s_hist):
        s = torch.stack(s_hist)
        mid = s.median()
        iqr = (s.quantile(0.75) - s.quantile(0.25)).clamp_min(1e-3)
        w = 0.5 * iqr
        self.th_on = mid + w
        self.th_off = mid - w

    def gate(self, s, p_prev):
        if self.mode == 'E0':
            return torch.zeros_like(s)
        if self.mode == 'E11':
            return s.clamp(0, 1)
        on = s >= self.th_on
        off = s <= self.th_off
        ph = torch.where(on, torch.ones_like(s),
                         torch.where(off, torch.zeros_like(s), p_prev))
        mid = 0.5 * (self.th_on + self.th_off)
        sur = torch.sigmoid((s - mid) / 0.05)
        return ph.detach() + sur - sur.detach()

    def forward(self, x, s, p_prev):
        p = self.gate(s, p_prev)
        u = F.relu(self.fc1(x))
        return self.fc2((1.0 + self.alpha * p) * u), p


def warmup(model, X, Y, nb=100):
    lam = 1.0 / model.tau_s
    s = torch.zeros(model.n); p = torch.zeros(model.n); hist = []
    g = torch.Generator().manual_seed(0)
    for t in range(nb):
        idx = torch.randint(0, len(X), (64,), generator=g)
        yb = Y[idx]
        if (t // BLOCK) % 2:
            yb = 1 - yb
        with torch.no_grad():
            logits, p = model(X[idx], s, p)
            acc = (logits.argmax(1) == yb).float().mean().item()
            r = 2 * acc - 1
            lam = (1.0 / model.tau_fast if r < 0 else 1.0 / model.tau_slow) \
                if model.mode == 'E6a' else lam
            s = (1 - lam) * s + lam * torch.sigmoid(model.w_s * r)
            p = p.detach()
            hist.append(s.clone())
    model.calibrate(hist)


def run(model, X, Y, opt, epochs=3, train=True, seed=0):
    lam = 1.0 / model.tau_s
    g = torch.Generator().manual_seed(seed + 99)
    s = torch.zeros(model.n); p = torch.zeros(model.n)
    accs, recs, trig, flips = [], [], [], []
    t0 = time.time()
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g) if train else torch.arange(len(X))
        ep_acc, ep_trig, n = 0, 0.0, 0
        for b0 in range(0, len(X) - 64, 64):
            idx = order[b0:b0 + 64]
            yb = Y[idx]
            if (b0 // 64 // BLOCK) % 2:
                yb = 1 - yb
            logits, p = model(X[idx], s, p)
            loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                acc = (logits.argmax(1) == yb).float().mean().item()
                r = 2 * acc - 1
                lam_t = (1.0 / model.tau_fast if r < 0 else 1.0 / model.tau_slow) \
                    if model.mode == 'E6a' else lam
                s = (1 - lam_t) * s + lam_t * torch.sigmoid(model.w_s * r)
                pn = p.detach()
                flips.append(float(((pn > 0.5) != (p > 0.5)).float().mean()))
                p = pn
                trig.append(p.mean().item())
                accs.append(acc)
                ep_acc += acc; n += 1
            if train:
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    return np.array(accs), float(np.mean(trig)), float(np.mean(flips) * BLOCK), time.time() - t0


def recovery(accs, block_trials=BLOCK):
    """每次规则切换后，用多少试次把 batch 精度拉回 0.9（最多看 60 试次）"""
    recs = []
    nb = 938 // block_trials
    for k in range(1, nb):
        start = k * block_trials
        win = accs[start:start + 60]
        if len(win) < 60:
            break
        hit = np.where(win >= 0.9)[0]
        recs.append(int(hit[0]) if len(hit) else 60)
    return recs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--modes', type=str, default='E0,E6,E6a,E11')
    ap.add_argument('--tf', type=float, default=2.0)
    ap.add_argument('--ts', type=float, default=50.0)
    args = ap.parse_args()

    Xtr, Ytr = synth(60000, 0)
    Xte, Yte = synth(10000, 1)
    print(f'data {tuple(Xtr.shape)}  block={BLOCK} batches')
    print(f"{'mode':6s} {'seed':>4s} {'acc':>6s} {'rec':>5s} {'trig':>6s} {'alpha':>6s} {'flip/blk':>8s} {'t/epoch':>8s}")
    summary = {}
    modes = args.modes.split(',')
    for mode in modes:
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            m = Net(n=args.n, mode=mode, tau_fast=args.tf, tau_slow=args.ts)
            if mode == 'E6':
                warmup(m, Xtr, Ytr)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            accs, trig, fpb, dt = run(m, Xtr, Ytr, opt, epochs=args.epochs, seed=seed)
            te, _, _, _ = run(m, Xte, Yte, None, epochs=1, train=False, seed=seed + 7)
            rec = recovery(accs)
            summary.setdefault(mode, []).append((float(te.mean()), float(np.mean(rec))))
            print(f"{mode:6s} {seed:4d} {te.mean():6.3f} {np.mean(rec):5.1f} "
                  f"{trig:6.3f} {m.alpha.item():+6.2f} {fpb:6.1f} {dt/args.epochs:8.1f}s")
    print('\n== 汇总 (mean±sd)')
    for mode, v in summary.items():
        a = np.array(v)
        print(f"{mode:6s} test_acc {a[:,0].mean():.3f}±{a[:,0].std():.3f}   "
              f"recovery {a[:,1].mean():.1f}±{a[:,1].std():.1f} trials")
