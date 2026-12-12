"""闭环模型 v2：c 表示读出层学到的补偿（logit 偏移）。
关键修正：c 弛豫到 gamma*(1-match)，即失配时读出层把输出拉回来（吸收）。"""
import numpy as np
sig=lambda x:1/(1+np.exp(-x))
def sim(lam=0.1,B=40,T=800,w=2.0,thon=0.65,thoff=0.35,
        tau=30.0,k=6.0,gamma=6.0,switch=True,seed=0):
    rng=np.random.default_rng(seed)
    s=0.5; p=0; c=0.0; A=[];P=[]
    for t in range(T):
        R=(1 if (t//B)%2 else 0) if switch else 0
        match=1.0 if p==R else 0.0
        a=sig(k*(match-0.5)+c+0.2*rng.standard_normal())
        A.append(a); P.append(p)
        r=1.0 if rng.random()<a else -1.0          # 逐试次二值奖励
        s=(1-lam)*s+lam*sig(w*r)
        if s>=thon: p=1
        elif s<=thoff: p=0
        c=c+(1/tau)*(gamma*(1-match)-c)
    return np.array(A),np.array(P)
def summ(A,P,B=40,skip=10):
    A=A[skip*B:]; P=P[skip*B:]
    blocks=[A[i*B:(i+1)*B].mean() for i in range(len(A)//B)]
    return A.mean(), np.std(blocks), (np.mean(P) if len(P) else 0)
for tag,sw in [('静态',False),('切换',True)]:
    A,P=sim(switch=sw); m,sd,pm=summ(A,P)
    print(f"{tag:4s} 精度 {m:.3f} | 块间SD {sd:.3f} | 门开比例 {pm:.2f}")

print("\n=== 扫 tau：看门能否开始翻转 ===")
print(f"{'tau':>5} {'精度':>6} {'块间SD':>7} {'门开比例':>8}")
for tau in [40,60,80,120,200]:
    A,P=sim(switch=True,tau=tau); m,sd,pm=summ(A,P)
    print(f"{tau:5d} {m:6.3f} {sd:7.3f} {pm:8.2f}")
