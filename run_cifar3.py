"""CIFAR 收尾：nosub 补 s1-s2，latch r=0.35 跑 s0-s2（设备降频，3 seeds）。"""
import hsg_v2 as H
from run_gemini import runs
d = H.cifar_catdog()
runs('C', 'cifar_cd', d, [('nosub', 0.0)], seeds=[1, 2], warm_epochs=6, adapt_epochs=2, K=5)
runs('C', 'cifar_cd', d, [('latch', 0.35)], seeds=range(3), warm_epochs=6, adapt_epochs=2, K=5)
