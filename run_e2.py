"""补 digits 上的「从不减除」臂，凑齐 Table 9A。"""
import hsg_v2 as H
from run_gemini import runs
runs('E', 'digits3v8', H.digits_pair(3, 8, seed=0), [('latch', 0.0)],
     warm_epochs=2, adapt_epochs=2, K=5)
