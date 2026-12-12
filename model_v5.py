"""模型 v5：tau 从数据标定(35)，精度用不对称代价 acc=1-|pred-R|。"""
import numpy as np
sig=lambda x:1/(1+np.exp(-x))
def sim(lam=0.1,B=40,T=800,w=2.0,thon=0.65,thoff=0.35,tau=35.0,switch=True,seed=0):
    rng=np.random.default_rng(seed)
    s=0.5; p=0; Rhat=0.0; A=[];P=[]
    for t in range(T):
        R=(1 if (t//B)%2 else 0) if switch else 0
        pred = Rhat if p==0 else 1-Rhat
        a = float(np.clip(1.0-abs(pred-R) + 0.05*rng.standard_normal(),0,1))   # 不对称
        A.append(a); P.append(p)
        s=(1-lam)*s+lam*sig(w*(2*a-1))
        if s>=thon: p=1
        elif s<=thoff: p=0
        target = R if p==0 else 1-R
        Rhat=Rhat+(1/tau)*(target-Rhat)
    return np.array(A),np.array(P)
def summ(A,P,skip=8,B=40):
    A=A[skip*B:];P=P[skip*B:]
    blocks=[A[i*B:(i+1)*B].mean() for i in range(len(A)//B)]
    return A.mean(),np.std(blocks),P.mean(),int(np.sum(np.abs(np.diff(P))>0.5))
print(f"{'情形':>12} {'精度':>6} {'门开':>5} {'翻转':>5}   实验值")
A,P=sim(switch=False); r=summ(A,P)
print(f"{'静态':>12} {r[0]:6.3f} {r[2]:5.2f} {r[3]:5d}   (0.997, 门开~1)")
exp={'宽':(0.742,0.75),'中':(0.571,0.41),'窄':(0.370,0.06)}
for thon,thoff,name in [(0.65,0.35,'宽'),(0.75,0.55,'中'),(0.80,0.60,'窄')]:
    A,P=sim(switch=True,thon=thon,thoff=thoff); m,sd,pm,fl=summ(A,P)
    e=exp[name]
    print(f"{name:>12} {m:6.3f} {pm:5.2f} {fl:5d}   ({e[0]:.3f}, 门开 {e[1]:.2f})")
