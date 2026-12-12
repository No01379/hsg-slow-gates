"""Table 3：门控变化后的恢复曲线，T=80/160，3 种子，原实现同口径。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4)
class Net(nn.Module):
    def __init__(s,n=128,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(784,n); s.fc2=nn.Linear(n,10)
        s.alpha=nn.Parameter(torch.tensor(a))
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))
def run(X,Y,T,seed,epochs=2):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+11)
    mask=(torch.rand(128,generator=g)<0.5).float()
    bins=np.zeros(5); cnt=np.zeros(5); step=0; since=0
    for ep in range(epochs):
        for b in range(len(X)//64):
            if T>0 and step>0 and step%T==0:
                mask=(torch.rand(128,generator=g)<0.5).float(); since=0
            sel=torch.randint(0,len(X),(64,),generator=g)
            logits=m(X[sel],mask); loss=F.cross_entropy(logits,Y[sel])
            with torch.no_grad():
                acc=(logits.argmax(1)==Y[sel]).float().mean().item()
                bi=min(4,since//10); bins[bi]+=acc; cnt[bi]+=1
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
            step+=1; since+=1
    return bins/cnt
Xtr,Ytr,_,_=M.fetch()
X=torch.from_numpy(Xtr.reshape(len(Xtr),-1))[:20000]; Y=torch.from_numpy(Ytr)[:20000]
for T in [160,80]:
    v=[run(X,Y,T,s) for s in range(3)]
    prof=np.mean(v,axis=0)
    print(f'T={T}:', ' '.join(f'{x:.2f}' for x in prof),flush=True)
