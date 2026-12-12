"""带宽实验：固定阈值 (0.65,0.35) vs (0.80,0.60)，漏积分。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Leaky(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.ws=torch.tensor(2.0)
    def forward(s,x,st,pp,thon,thoff):
        p=torch.where(st>=thon,torch.ones_like(st),torch.where(st<=thoff,torch.zeros_like(st),pp))
        return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p)),p
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(seed,thon,thoff,lam=0.1):
    torch.manual_seed(seed); m=Leaky(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); A=[]; g=torch.Generator().manual_seed(seed+3); flips=0
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,pp=m(X[idx],st,p,thon,thoff); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                prev=(p>0.5).sum().item()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.ws*rv)
                p=pp
                new=(torch.where(st>=thon,torch.ones_like(st),torch.where(st<=thoff,torch.zeros_like(st),p))>0.5).sum().item()
                if ph==1:
                    flips+=abs(new-prev); A.append(ok.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A)),flips
for th in [(0.65,0.35),(0.80,0.60)]:
    v=[run(s,*th) for s in range(3)]
    a=[round(x[0],3) for x in v]
    print(f'band {th} per-seed {a} mean {np.mean(a):.3f} sd {np.std(a,ddof=1):.3f}',flush=True)
