"""三组补强实验：
 A. 计数器设计消融（正确时扣减 / 不扣减 / 指数衰减）
 B. 奖励噪声鲁棒性（ε = 0, .1, .2, .3）—— 锁存 vs 漏积分
 C. 非周期切换（块长随机 20–60）
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_twoalpha as T
torch.set_num_threads(4)
B0=40

class Net(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2)
        s.alpha=torch.tensor(a); s.w_s=torch.full((n,),2.0)
        s.th_on=torch.full((n,),0.6); s.th_off=torch.full((n,),0.4); s.n=n
    def forward(s,x,p): return s.fc2((1+s.alpha*p)*F.relu(s.fc1(x)))

def run(X,Y,seed,mode='latch',cvar='dec',noise=0.0,K=5,sched=None,epochs=1):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+5)
    p=torch.zeros(m.n); c=0.0; st=torch.full((m.n,),0.5); lam=0.1; A=[]
    for phase in range(2):
        order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            flip = sched[bi] if sched is not None else ((bi//B0)%2==1)
            if phase==1 and flip: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if noise>0:
                        rnd=torch.rand(64,generator=g)
                        err=((1-ok)*(rnd>=noise).float()+ok*(rnd<noise).float())
                        e=int(err.sum()); per_acc=1.0-e/64.0
                    else:
                        e=int((1-ok).sum()); per_acc=acc
                    if mode=='latch':
                        if cvar=='dec':
                            c=max(0.0, c+e-(64 if e==0 else 0))
                        elif cvar=='nodec':
                            c+=e
                        else:
                            c=0.9*c+e
                        if c>=K*64: p=1.0-p; c=0.0
                    else:
                        r=2*per_acc-1
                        st=(1-lam)*st+lam*torch.sigmoid(m.w_s*r)
                        on=st>=m.th_on; off=st<=m.th_off
                        p=torch.where(on,torch.ones_like(st),torch.where(off,torch.zeros_like(st),p))
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

if __name__=='__main__':
    t0=time.time(); X,Y=T.build()
    print("== A. 计数器设计消融（无噪声）")
    for cv in ['dec','nodec','decay']:
        v=[run(X,Y,s,cvar=cv) for s in range(3)]
        print(f"  {cv:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
    print("== B. 奖励噪声（ε）")
    print(f"  {'noise':>5s} {'latch':>7s} {'leaky':>7s}")
    for eps in [0.0,0.1,0.2,0.3]:
        a=[run(X,Y,s,mode='latch',noise=eps) for s in range(2)]
        b=[run(X,Y,s,mode='leaky',noise=eps) for s in range(2)]
        print(f"  {eps:5.1f} {np.mean(a):7.3f} {np.mean(b):7.3f}")
    print("== C. 非周期切换（块长 U{20..60}）")
    rng=np.random.default_rng(0)
    sch=[]; cur=0; flip=False; L=int(rng.integers(20,61))
    for bi in range(((60000-64)//64)):
        if cur>=L: flip=not flip; cur=0; L=int(rng.integers(20,61))
        sch.append(flip); cur+=1
    for mode in ['latch','none']:
        v=[run(X,Y,s,mode=mode,sched=sch) for s in range(2)]
        print(f"  {mode:6s} {np.mean(v):.3f}")
    print(f"总耗时 {time.time()-t0:.0f}s")
