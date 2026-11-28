"""LSTM 控制增益的超参搜索：排除"基线被训坏"的质疑。"""
import sys, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T

torch.set_num_threads(4)
BLOCK = 40


class LSTMGate(nn.Module):
    def __init__(self, h=16):
        super().__init__()
        self.h = h
        self.cell = nn.LSTMCell(2, h); self.out = nn.Linear(h, 1)

    def init(self):
        return (torch.zeros(1, self.h), torch.zeros(1, self.h))

    def forward(self, acc, ap, st):
        h, c = self.cell(torch.tensor([[acc, ap]]), st)
        return -2.0 * torch.sigmoid(self.out(h))[0, 0], (h, c)


class Net(nn.Module):
    def __init__(self, n=64):
        super().__init__()
        self.fc1 = nn.Linear(64, n); self.fc2 = nn.Linear(n, 2); self.n = n

    def forward(self, x, alpha):
        return self.fc2(F.relu(self.fc1(x)) * (1.0 + alpha))


def run(lr, hid, win, seed):
    torch.manual_seed(seed)
    m, l = Net(), LSTMGate(hid)
    opt = torch.optim.Adam(list(m.parameters()) + list(l.parameters()), lr=lr)
    st = l.init(); ap, apv = 0.0, 0.5; A = []
    for phase in range(2):
        g = torch.Generator().manual_seed(seed * 10 + phase)
        order = torch.randperm(len(X), generator=g)
        nb = (len(X) - 64) // 64
        for w0 in range(0, nb, win):
            st = (st[0].detach(), st[1].detach()); lsum = 0.0
            for b in range(w0, min(w0 + win, nb)):
                idx = order[b*64:(b+1)*64]; yb = Y[idx]
                if phase == 1 and (b // BLOCK) % 2: yb = 1 - yb
                alpha, st_new = l(ap, apv, st)
                logits = m(X[idx], alpha); loss = F.cross_entropy(logits, yb)
                lsum = lsum + loss
                with torch.no_grad():
                    ac = (logits.argmax(1) == yb).float().mean().item()
                    if phase == 1: A.append(ac)
                st = st_new; apv = float(alpha.detach()); ap = ac
            lsum.backward(); torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(l.parameters()), 1.0)
            opt.step(); opt.zero_grad()
    return float(np.mean(A))


X, Y = T.build()
print(f"{'lr':>7s} {'hid':>4s} {'win':>4s} {'acc':>6s}")
best = (0, None)
for lr, hid, win in itertools.product([3e-4, 1e-3, 3e-3], [16, 32], [10]):
    vals = [run(lr, hid, win, s) for s in range(2)]
    a = float(np.mean(vals))
    print(f"{lr:7.0e} {hid:4d} {win:4d} {a:6.3f}")
    if a > best[0]: best = (a, (lr, hid, win))
print('best', best)
for win in [5, 20]:
    a = float(np.mean([run(best[1][0], best[1][1], win, s) for s in range(2)]))
    print(f"best cfg, win={win}: {a:.3f}")
