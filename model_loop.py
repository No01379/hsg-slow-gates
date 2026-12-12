"""最小闭环模型：s（慢状态）、p（门）、c（读出层补偿）。
目的：能否同时复现 (a) 静态任务不振荡 (b) 切换任务 2-周期。"""
import numpy as np
sig=lambda x:1/(1+np.exp(-x))
def sim(lam=0.1,B=40,T=400,w=2.0,thon=0.65,thoff=0.35,
        tau=30.0,gamma=3.0,rule_period=None,seed=0):
    rng=np.random.default_rng(seed)
    s=0.5; p=0; c=0.0; accs=[];ps=[]
    for t in range(T):
        R=(1 if (t//B)%2 else 0) if rule_period else 0      # 规则（或无切换）
        match=1.0 if p==R else 0.0
        # 准确率：匹配则高，不匹配则低；c 是读出层学到的补偿
        a=sig(4.0*(match-0.5)+c+0.3*rng.standard_normal())
        accs.append(a); ps.append(p)
        # 慢状态：做对推高（w>0，与实现一致）
        s=(1-lam)*s+lam*sig(w*(2*a-1))
        # 门：迟滞
        if s>=thon: p=1
        elif s<=thoff: p=0
        # 读出层补偿：向 mismatch 的反方向漂移
        c=(1-1/tau)*c+(1/tau)*gamma*(match-0.5)
    return np.array(accs),np.array(ps)
def stats(a,p,B=40):
    blocks=[a[i*B:(i+1)*B].mean() for i in range(len(a)//B)]
    return np.mean(a), np.std(blocks), np.corrcoef(p,a)[0,1]
for tag,period in [('静态（无切换）',None),('切换（每 B 翻）',True)]:
    a,p=sim(rule_period=period)
    m,sd,corr=stats(a,p)
    print(f"{tag:14s} 精度 {m:.3f} | 块间标准差 {sd:.3f} | corr(p,a) {corr:+.2f}")
