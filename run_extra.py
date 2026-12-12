"""补丁：bc/wine 重跑 + 设计规则 r_ref >= q0 + K/B 的验证。"""
import sys, hsg_v2 as H
from run_gemini import runs
part = sys.argv[1]
if part == 'bw':
    for name in ['bc', 'wine']:
        runs('B', name, H.tabular(name), [('none', 0.0), ('latch', 0.05)],
             warm_epochs=2, adapt_epochs=2, K=5)
elif part == 'd':
    d = H.digits_pair(3, 8, seed=0)
    runs('D', 'digits3v8', d, [('latch', r) for r in (0.05, 0.15, 0.25)],
         warm_epochs=2, adapt_epochs=2, K=5)
