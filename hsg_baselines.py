"""主对照：无门控 / GLU / LSTM 控制增益 / 计数器锁存（本文）。

任务：digits 3 vs 8，规则每 40 batch 反转；统一协议：静态预热 1 epoch + 切换 1 epoch。
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T

torch.set_num_threads(4)
BLOCK = 40
K_LATCH = 320          # 样本数，约 5 个 batch
WIN = 10               # LSTM 的截断 BPTT 窗口


class MLP(nn.Module):
    def __init__(self, n=64, mode='mlp'):
        super().__init__()
        self.mode = mode
        self.fc1 = nn.Linear(64, n)
        if mode == 'glu':
            self.gate = nn.Linear(64, n)
        if mode == 'latch':
            self.alpha = nn.Parameter(torch.tensor(-2.0))
        self.fc2 = nn.Linear(n, 2)
        self.n = n

    def forward(self, x, alpha=0.0):
        u = self.fc1(x)
        if self.mode == 'glu':
            u = u * torch.sigmoid(self.gate(x))
        return self.fc2(u * (1.0 + alpha))


class LSTMGate(nn.Module):
    def __init__(self, h=16):
        super().__init__()
        self.cell = nn.LSTMCell(2, h)
        self.out = nn.Linear(h, 1)

    def init(self):
        return (torch.zeros(1, 16), torch.zeros(1, 16))

    def forward(self, acc, alpha_prev, state):
        inp = torch.tensor([[acc, alpha_prev]], dtype=torch.float32)
        h, c = self.cell(inp, state)
        alpha = -2.0 * torch.sigmoid(self.out(h))[0, 0]
        return alpha, (h, c)


def run(model, lstm, X, Y, seed, epochs_pre=1, epochs_run=1):
    params = list(model.parameters()) + (list(lstm.parameters()) if lstm else [])
    opt = torch.optim.Adam(params, lr=1e-3)
    p = torch.zeros(model.n); c = 0.0; A = []
    st = lstm.init() if lstm else None
    alpha_prev = 0.0; acc_prev = 0.5
    for phase in range(2):
        g = torch.Generator().manual_seed(seed * 10 + phase)
        order = torch.randperm(len(X), generator=g)
        nb = (len(X) - 64) // 64
        for w0 in range(0, nb, WIN if lstm else nb):
            if lstm:
                st = (st[0].detach(), st[1].detach())
            lsum = 0.0
            for b in range(w0, min(w0 + (WIN if lstm else nb), nb)):
                idx = order[b*64:(b+1)*64]; yb = Y[idx]
                if phase == 1 and (b // BLOCK) % 2: yb = 1 - yb
                if lstm:
                    alpha, st_new = lstm(acc_prev, alpha_prev, st)
                    logits = model(X[idx], alpha)
                else:
                    mod = (model.alpha * p) if model.mode == 'latch' else 0.0
                    logits = model(X[idx], mod)
                loss = F.cross_entropy(logits, yb)
                lsum = lsum + loss
                with torch.no_grad():
                    acc = (logits.argmax(1) == yb).float().mean().item()
                    if model.mode == 'latch' and phase == 1:
                        errs = int((1 - (logits.argmax(1) == yb).float()).sum().item())
                        c = c + errs - (0 if acc < 0.9 else int((logits.argmax(1) == yb).float().sum().item()))
                        c = max(0.0, c)
                        if c >= K_LATCH: p = 1.0 - p; c = 0.0
                    if phase == 1: A.append(acc)
                if lstm:
                    st = st_new
                    alpha_prev = float(alpha.detach())
                    acc_prev = acc
                if not lstm:
                    lsum.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); opt.zero_grad(); lsum = 0.0
            if lstm:
                lsum.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad()
    return np.array(A)


if __name__ == '__main__':
    NS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    X, Y = T.build()
    print(f"{'model':18s} {'seed':>4s} {'acc':>6s} {'params':>7s}")
    for tag, mode, use_lstm in [('MLP (no gate)', 'mlp', False), ('GLU', 'glu', False),
                                ('LSTM-controlled', 'mlp', True), ('HSG latch (ours)', 'latch', False)]:
        for seed in range(NS):
            torch.manual_seed(seed)
            m = MLP(mode=mode); l = LSTMGate() if use_lstm else None
            npar = sum(p.numel() for p in m.parameters()) + (sum(p.numel() for p in l.parameters()) if l else 0)
            A = run(m, l, X, Y, seed)
            print(f"{tag:18s} {seed:4d} {A.mean():6.3f} {npar:7d}")
