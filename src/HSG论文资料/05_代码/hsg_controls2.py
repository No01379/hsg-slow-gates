"""三组补充对照：
 A. 第二数据集（breast cancer，非图像二分类）
 B. 鲁棒性（学习率 x 隐层宽度）
 C. Oracle（直接告知当前规则）——分解检测代价
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
from sklearn.datasets import load_breast_cancer
import hsg_twoalpha as T

torch.set_num_threads(4)
BLOCK = 40


def load_bc(n_total=60000, noise=0.35, seed=0):
    d = load_breast_cancer()
    X = d.data.astype(np.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    y = d.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    rep = n_total // len(X) + 1
    Xa = np.repeat(X, rep, 0)[:n_total]; ya = np.repeat(y, rep)[:n_total]
    Xa = Xa + noise * rng.standard_normal(Xa.shape).astype(np.float32)
    return torch.from_numpy(Xa), torch.from_numpy(ya)


class Net(nn.Module):
    def __init__(self, d_in, n=64, alpha=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(d_in, n); self.fc2 = nn.Linear(n, 2)
        self.alpha = torch.tensor(alpha); self.n = n
    def forward(self, x, p):
        return self.fc2((1.0 + self.alpha * p) * F.relu(self.fc1(x)))


def run(X, Y, mode='latch', K=320, seed=0, lr=1e-3, n=64, epochs=1):
    torch.manual_seed(seed)
    m = Net(X.shape[1], n); opt = torch.optim.Adam(m.parameters(), lr=lr)
    p, c = torch.zeros(m.n), 0.0; A = []
    for phase in range(2):
        g = torch.Generator().manual_seed(seed*10+phase)
        order = torch.randperm(len(X), generator=g)
        for bi in range((len(X)-64)//64):
            idx = order[bi*64:(bi+1)*64]; yb = Y[idx]
            flipped = (bi // BLOCK) % 2 == 1
            if phase == 1 and flipped: yb = 1-yb
            if mode == 'oracle':
                p = torch.full((m.n,), 1.0 if (phase==1 and flipped) else 0.0)
            logits = m(X[idx], p); loss = F.cross_entropy(logits, yb)
            with torch.no_grad():
                ok = (logits.argmax(1)==yb).float(); acc = ok.mean().item()
                if phase == 1 and mode == 'latch':
                    c += int((1-ok).sum())
                    if acc >= 0.9: c = max(0.0, c-int(ok.sum()))
                    if c >= K: p = 1.0-p; c = 0.0
                if phase == 1: A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))


if __name__=='__main__':
    t0=time.time()
    print("== A. 第二数据集（breast cancer, 30 维）")
    Xb, Yb = load_bc()
    for mode in ['latch','oracle']:
        v=[run(Xb,Yb,mode=mode,seed=s) for s in range(3)]
        print(f"  {mode:7s} acc {np.mean(v):.3f}  (seeds {[round(x,3) for x in v]})")
    print("== B. 鲁棒性（digits, latch）")
    Xd, Yd = T.build()
    for n in [32,64,128]:
        for lr in [3e-4,1e-3,3e-3]:
            v=[run(Xd,Yd,mode='latch',seed=s,lr=lr,n=n) for s in range(2)]
            print(f"  n={n:3d} lr={lr:.0e}  acc {np.mean(v):.3f}")
    print("== C. Oracle 分解（digits）")
    for mode in ['latch','oracle']:
        v=[run(Xd,Yd,mode=mode,seed=s) for s in range(3)]
        print(f"  {mode:7s} acc {np.mean(v):.3f}  预测 1-K/B={1-5/40:.3f}")
    print(f"总耗时 {time.time()-t0:.0f}s")
