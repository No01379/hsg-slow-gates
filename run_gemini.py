"""补实验驱动：A=MNIST 计数/动作、B=数据集种子、C=CIFAR 参考率。

每次运行立即写一行到 out/gemini_<group>.csv，进程中断也不丢数据。
用法：python3 run_gemini.py A | B | C
"""
import sys, os, csv, json, time, numpy as np, torch
import hsg_v2 as H

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)


def log(group, row):
    p = os.path.join(OUT, f'gemini_{group}.csv')
    new = not os.path.exists(p)
    with open(p, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new: w.writeheader()
        w.writerow(row)
        f.flush()


def runs(group, tag, data, modes, seeds=range(5), **kw):
    Xtr, Ytr, Xte, Yte = data
    for mode, r in modes:
        for s in seeds:
            t0 = time.time()
            res = H.run(Xtr, Ytr, Xte, Yte, mode=mode, seed=s, r_ref=r, **kw)
            row = dict(tag=tag, mode=mode, r_ref=r, seed=s, acc=round(res['acc'], 4),
                       q0=round(res['q0'], 4), T_rec=round(res['T_rec'], 2),
                       flips=res['flips'], false=res['false_flips'], sec=round(time.time() - t0, 1))
            log(group, row)
            print(f"{tag:12s} {mode:12s} r={r:<5} s={s} acc={res['acc']:.4f} "
                  f"q0={res['q0']:.3f} T={res['T_rec']:.1f} fl={res['flips']}/{res['false_flips']} "
                  f"({row['sec']}s)", flush=True)
            del res


if __name__ == '__main__':
    group = sys.argv[1] if len(sys.argv) > 1 else 'A'

    if group == 'A':
        d = H.mnist_pair(3, 8)
        runs('A', 'mnist3v8', d, [
            ('none', 0.0), ('nosub', 0.0),
            ('latch', 0.0), ('latch', 0.05), ('latch', 0.1), ('latch', 0.2), ('latch', 0.35),
            ('ph', 0.05), ('reset', 0.05),
            ('flip_oracle', 0.0), ('reset_oracle', 0.0),
        ], warm_epochs=2, adapt_epochs=2, K=5)

    elif group == 'B':
        sets = [('mnist0v1', H.mnist_pair(0, 1)), ('digits3v8', H.digits_pair(3, 8, seed=0)),
                ('digits0v1', H.digits_pair(0, 1, seed=0)), ('bc', H.tabular('bc')),
                ('wine', H.tabular('wine'))]
        for name, d in sets:
            runs('B', name, d, [('none', 0.0), ('latch', 0.05)], warm_epochs=2, adapt_epochs=2, K=5)

    elif group == 'E':
        d = H.digits_pair(3, 8, seed=0)
        runs('E', 'digits3v8', d, [
            ('nosub', 0.0), ('latch', 0.05), ('latch', 0.15), ('ph', 0.05), ('decay', 0.0),
            ('reset', 0.05), ('flip_oracle', 0.0), ('reset_oracle', 0.0),
        ], warm_epochs=2, adapt_epochs=2, K=5)

    elif group == 'C':
        d = H.cifar_catdog()
        runs('C', 'cifar_cd', d, [('none', 0.0), ('nosub', 0.0), ('latch', 0.25),
                                  ('latch', 0.35), ('latch', 0.45)],
             warm_epochs=6, adapt_epochs=2, K=5)
