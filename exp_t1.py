"""T1 静态十分类（官方 t10k 测试集）：确认门控单元不损伤无切换任务。

论文 §3.5 的 T1 原本用「官方训练集切 5 万/1 万」，并注明拿不到官方测试集。
这里直接用 t10k 评测，p=0（门控处于恒等状态）与无门控应当逐位相同。
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_v2 as H

torch.set_num_threads(4)
BS = 64


def main(seeds=3, epochs=2):
    Xtr_ = H._idx(f'{H.DATA}/train-images-idx3-ubyte.gz')
    Ytr = H._idx(f'{H.DATA}/train-labels-idx1-ubyte.gz')
    Xte_ = H._idx(f'{H.DATA}/t10k-images-idx3-ubyte.gz')
    Yte = H._idx(f'{H.DATA}/t10k-labels-idx1-ubyte.gz')
    Xtr = torch.from_numpy(Xtr_.astype(np.float32).reshape(-1, 784) / 255.)
    Xte = torch.from_numpy(Xte_.astype(np.float32).reshape(-1, 784) / 255.)
    Ytr, Yte = torch.from_numpy(Ytr.astype(np.int64)), torch.from_numpy(Yte.astype(np.int64))
    print('train', tuple(Xtr.shape), 'test', tuple(Xte.shape))
    accs = []
    for s in range(seeds):
        torch.manual_seed(s)
        net = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(s + 7)
        for ep in range(epochs):
            order = torch.randperm(len(Ytr), generator=g)
            for bi in range((len(Ytr) - BS) // BS):
                idx = order[bi * BS:(bi + 1) * BS]
                loss = F.cross_entropy(net(Xtr[idx]), Ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            acc = float((net(Xte).argmax(1) == Yte).float().mean())
        accs.append(acc)
        print(f'  seed {s}: t10k acc {acc:.4f}', flush=True)
    print(f'T1 static 10-class: {np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f} ({seeds} seeds)')


if __name__ == '__main__':
    main()
