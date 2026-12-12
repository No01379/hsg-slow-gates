"""奖励噪声（零均值版本）：e' = e + X - Y, X,Y ~ Bin(64, eps)，去掉 A 组原实现的向上偏置。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_twoalpha as T
torch.set_num_threads(4); B0=40
class Net(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2)
        s.alpha=torch.tensor(a); s.w_s=torch.full((n,),2.0)
        s.th_on=torch.full((n,),0.6); s.th_off=torch.full((n,),0.4); s.n=n
    def forward(s,x,p): return s.fc2((1+s.alpha*p)*F.relu(s.fc1(x)))
def run(X,Y,seed,mode,eps,K=5):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+5); p=torch.zeros(m.n); c=0.0
    st=torch.full((m.n,),0.5); lam=0.1; A=[]
    for phase in range(2):
        order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B0)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    e=int((1-ok).sum())
                    if eps>0:
                        Xn=int((torch.rand(64,generator=g)<eps).sum())
                        Yn=int((torch.rand(64,generator=g)<eps).sum())
                        e=max(0,min(64,e+Xn-Yn))
                    if mode=='latch':
                        c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    else:
                        r=2*(1-e/64)-1
                        st=(1-lam)*st+lam*torch.sigmoid(m.w_s*r)
                        on=st>=m.th_on; off=st<=m.th_off
                        p=torch.where(on,torch.ones_like(st),torch.where(off,torch.zeros_like(st),p))
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
X,Y=T.build()
print(f"{'eps':>4s} {'latch':>7s} {'leaky':>7s}")
for eps in [0.0,0.05,0.1,0.2,0.3]:
    a=[run(X,Y,s,'latch',eps) for s in range(3)]
    b=[run(X,Y,s,'leaky',eps) for s in range(3)]
    print(f"{eps:4.2f} {np.mean(a):7.3f} {np.mean(b):7.3f}")
