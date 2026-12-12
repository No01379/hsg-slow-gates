"""汇总 out/gemini_*.csv -> out/RESULTS_gemini.md"""
import os, csv, numpy as np
from collections import OrderedDict

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'out')
NAME = {'none': '无门控', 'nosub': '原计数器（clean-batch 减除）', 'latch': 'CUSUM',
        'ph': 'Page–Hinkley', 'decay': '指数衰减计数器', 'reset': 'CUSUM + 重置读出',
        'flip_oracle': 'Flip-Oracle（知道边界）', 'reset_oracle': 'Reset-Oracle（知道边界）'}


def load(g):
    p = os.path.join(OUT, f'gemini_{g}.csv')
    if not os.path.exists(p): return []
    return [r for r in csv.DictReader(open(p)) if r['acc'] not in ('', 'nan')]


def groups(rows, key):
    d = OrderedDict()
    for r in rows: d.setdefault(key(r), []).append(r)
    return d


def fmt(rows, key, extra=False, label=None):
    s = ['| 配置 | 精度 (mean ± SD) | n |' + (' q0 | T_rec | 触发/虚警 |' if extra else ''),
         '|---|---|---|' + ('---|---|---|' if extra else '')]
    for k, v in groups(rows, key).items():
        a = np.array([float(x['acc']) for x in v])
        sd = a.std(ddof=1) if len(a) > 1 else 0.0
        line = f'| {label(k, v) if label else k} | {a.mean():.3f} ± {sd:.3f} | {len(a)} |'
        if extra:
            q0 = np.mean([float(x['q0']) for x in v]); T = np.mean([float(x['T_rec']) for x in v])
            line += (f' {q0:.3f} | {"—" if np.isnan(T) else f"{T:.1f}"} | '
                     f'{sum(int(x["flips"]) for x in v)}/{sum(int(x["false"]) for x in v)} |')
        s.append(line)
    return '\n'.join(s)


A, B, C, E = load('A'), load('B'), load('C'), load('E')
L = ['# 三项补实验：结果汇总', '',
     '统一内核 `hsg_v2.py`：带参考率 CUSUM $c_t=\\max(0,c_{t-1}+n_t-Mr_{ref})$（阈值 $MK$），'
     '**检测只读训练流错误数**，**精度在独立测试流上评测**（MNIST 用官方 t10k；digits/bc/wine 先划分后加噪）。'
     '$M=64$，$K=5$，$B=40$，warm-up 2 epochs，adaptation 2 epochs。', '']

if A:
    L += ['## A｜计数器与动作（MNIST 3v8，官方 t10k，5 seeds）', '',
          fmt(A, lambda r: (r['mode'], r['r_ref']), True,
              lambda k, v: NAME[k[0]] + (f' $r_{{ref}}$={k[1]}' if k[0] == 'latch' else '')), '']
if E:
    L += ['## A′｜同一组对照在论文主协议 digits 3v8 上（5 seeds）', '',
          fmt(E, lambda r: (r['mode'], r['r_ref']), True,
              lambda k, v: NAME[k[0]] + (f' $r_{{ref}}$={k[1]}' if k[0] in ('latch', 'ph', 'reset') else '')), '']
if B:
    L += ['## B｜五个数据集（先划分后加噪，5 seeds）', '',
          fmt(B, lambda r: (r['tag'], r['mode']), False, lambda k, v: f'{k[0]} / {NAME[k[1]]}'), '']
if C:
    L += ['## C｜CIFAR-10 cat/dog（warm-up 6 epochs；锁存臂 3 seeds）', '',
          fmt(C, lambda r: (r['mode'], r['r_ref']), True,
              lambda k, v: NAME[k[0]] + (f' $r_{{ref}}$={k[1]}' if k[0] == 'latch' else '')), '']
L += ['## 附实验', '',
      '- **T1 静态十分类（官方 t10k，3 seeds）**：0.9619 ± 0.0002。',
      '- **检测器看到的是哪个错误率（CIFAR，1 seed）**：warm-up 后 train err 0.215 / test err 0.259；'
      '失配段平均 train err 0.513 / test err 0.486。可行参考率区间 ≈ (0.215, 0.513)。',
      '- **无切换虚警**（MNIST 3v8，10 epochs × 2 seeds，3720 batches）：'
      '$r_{ref}\\in\\{0.02,0.05,0.08,0.11,0.14,0.20,0.35\\}$ 全部 0 次虚警。', '']
open(os.path.join(OUT, 'RESULTS_gemini.md'), 'w').write('\n'.join(L))
print('ok')
