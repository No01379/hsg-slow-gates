"""CIFAR 精简臂：原计数器 vs 参考率 0.35（5 seeds）+ 补 1 个 none 种子。"""
import hsg_v2 as H
from run_gemini import runs
d = H.cifar_catdog()
runs('C', 'cifar_cd', d, [('none', 0.0)], seeds=[4], warm_epochs=6, adapt_epochs=2, K=5)
runs('C', 'cifar_cd', d, [('nosub', 0.0), ('latch', 0.35)], seeds=range(5), warm_epochs=6, adapt_epochs=2, K=5)
