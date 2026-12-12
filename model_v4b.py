"""闭环模型 v4：把「吸收门」与「学习规则」分开。
R: 规则; p: 门; Rhat: 读出层信念, 追随 R xor p; 预测 = Rhat xor p。"""
import numpy as np
sig=lambda x:1/(1+np.exp(-x))
def sim(lam=0.1,B=40,T=800,w=2.0,thon=0.65,thoff=0.35,tau=40.0,
        switch=True,seed=0,noise=0.25):
    rng=np.random.default_rng(seed)
    s=0.5; p=0; Rhat=0.0; A=[];P=[]
    for t in range(T):
        R=(1 if (t//B)%2 else 0) if switch else 0
        pred = Rhat if p==0 else 1-Rhat
        correct = 1.0 if int(round(pred))==R else 0.0
        a = np.clip(correct + noise*rng.standard_normal(),0.02,0.98)
        A.append(a); P.append(p)
        s=(1-lam)*s+lam*sig(w*(2*a-1))
        if s>=thon: p=1
        elif s<=thoff: p=0
        target = R if p==0 else 1-R          # 门的状态下读出层该学成什么
        Rhat=Rhat+(1/tau)*(target-Rhat)
    return np.array(A),np.array(P)
def summ(A,P,skip=8,B=40):
    A=A[skip*B:];P=P[skip*B:]
    blocks=[A[i*B:(i+1)*B].mean() for i in range(len(A)//B)]
    return A.mean(),np.std(blocks),P.mean(),int(np.sum(np.abs(np.diff(P))>0.5))
import sys
for TAU in [40,80,150,300]:
  print(f"tau={TAU}")
  for thon,thoff,name in [(0.65,0.35,"宽"),(0.75,0.55,"中"),(0.80,0.60,"窄")]:
    A,P=sim(switch=True,thon=thon,thoff=thoff,tau=TAU); m,sd,pm,fl=summ(A,P)
    print(f"   {name} {m:6.3f} 门开 {pm:4.2f}")
  sys.exit()
print(f"{'情形':>14} {'精度':>6} {'块间SD':>7} {'门开':>5} {'翻转':>5}")
A,P=sim(switch=False); print(f"{'静态':>14} {summ(A,P)[0]:6.3f} {summ(A,P)[1]:7.3f} {summ(A,P)[2]:5.2f} {summ(A,P)[3]:5d}")
for thon,thoff,name in [(0.65,0.35,'切换 宽带'),(0.75,0.55,'切换 中带'),(0.80,0.60,'切换 窄带')]:
    A,P=sim(switch=True,thon=thon,thoff=thoff)
    m,sd,pm,fl=summ(A,P)
    print(f"{name:>14} {m:6.3f} {sd:7.3f} {pm:5.2f} {fl:5d}")
