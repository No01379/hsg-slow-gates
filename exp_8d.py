"""8D：CNN 与 attention 骨干，统一协议。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class CNN(nn.Module):
    def __init__(s):
        super().__init__(); s.c1=nn.Conv2d(1,8,3,padding=1); s.c2=nn.Conv2d(8,16,3,padding=1)
        s.fc=nn.Linear(16*7*7,64); s.out=nn.Linear(64,2,bias=False); s.n=64
    def forward(s,x,p=0.0):
        h=x.view(-1,1,28,28); h=F.max_pool2d(F.relu(s.c1(h)),2); h=F.max_pool2d(F.relu(s.c2(h)),2)
        h=F.relu(s.fc(h.flatten(1))); return s.out(h*(1.0-2.0*p))
class ATT(nn.Module):
    def __init__(s,d=784,n=64,patch=49,patches=16):
        super().__init__(); s.proj=nn.Linear(patch,patches); s.q=nn.Linear(patches,patches)
        s.k_=nn.Linear(patches,patches); s.v=nn.Linear(patches,patches)
        s.out=nn.Linear(patches,2,bias=False); s.n=patches; s.kd=patches; s.pd=patch; s.np=patches
    def forward(s,x,p=0.0):
        t=x.view(-1,s.np,s.pd); t=s.proj(t)
        a=torch.softmax(s.q(t)@s.k_(t).transpose(1,2)/s.kd**0.5,-1); t=t+(a@s.v(t))
        h=t.mean(1); return s.out(h*(1.0-2.0*p))
def run(X,Y,seed,Model,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Model(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ph==1:
                    n2=int((1-ok).sum()); c=max(0.0,c+n2-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
for tag,Model in [('attention',ATT)]:
    vl=[run(X,Y,s,Model) for s in range(2)]
    vn=[run(X,Y,s,Model,K=1e9) for s in range(2)]
    print(f'{tag:10s} latch {np.mean(vl):.3f}  none {np.mean(vn):.3f}',flush=True)
