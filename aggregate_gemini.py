"""汇总 out/gemini_*.csv -> 表格（均值±SD、配对差值、与 Proposition 1 的对比）。"""
import os, glob, csv, numpy as np
from collections import defaultdict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')


def load(g):
    p = os.path.join(OUT, f'gemini_{g}.csv')
    if not os.path.exists(p): return []
    with open(p) as f: return list(csv.DictReader(f))


def agg(rows, keyf):
    d = defaultdict(list)
    for r in rows:
        d[keyf(r)].append(float(r['acc']))
    return {k: (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)) for k, v in d.items()}


def table(rows, keyf, title):
    print(f'\n### {title}\n')
    print('| 配置 | 精度 (mean ± SD) | n |')
    print('|---|---|---|')
    for k, (m, s, n) in agg(rows, keyf).items():
        print(f'| {k} | {m:.3f} ± {s:.3f} | {n} |')


if __name__ == '__main__':
    A = load('A'); B = load('B'); C = load('C')
    if A:
        table(A, lambda r: f"{r['mode']} (r_ref={r['r_ref']})", 'A. MNIST 3v8（官方 t10k 评测，B=40, K=5, 5 seeds）')
        print('\n| 配置 | q0 | T_rec (batch) | 触发/虚警 |')
        print('|---|---|---|---|')
        d = defaultdict(list)
        for r in A: d[f"{r['mode']} (r={r['r_ref']})"].append(r)
        for k, v in d.items():
            print(f"| {k} | {np.mean([float(x['q0']) for x in v]):.3f} | "
                  f"{np.mean([float(x['T_rec']) for x in v]):.1f} | "
                  f"{sum(int(x['flips']) for x in v)}/{sum(int(x['false']) for x in v)} |")
    if B: table(B, lambda r: f"{r['tag']} / {r['mode']}", 'B. 五数据集（先划分后加噪，5 seeds）')
    if C:
        table(C, lambda r: f"{r['mode']} (r_ref={r['r_ref']})", 'C. CIFAR-10 cat/dog（5 seeds）')
        print('\n| 配置 | q0 | T_rec | 触发/虚警 |')
        print('|---|---|---|---|')
        d = defaultdict(list)
        for r in C: d[f"{r['mode']} (r={r['r_ref']})"].append(r)
        for k, v in d.items():
            print(f"| {k} | {np.mean([float(x['q0']) for x in v]):.3f} | "
                  f"{np.mean([float(x['T_rec']) for x in v]):.1f} | "
                  f"{sum(int(x['flips']) for x in v)}/{sum(int(x['false']) for x in v)} |")
