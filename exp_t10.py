"""Table 10：奖励粒度 per-trial vs per-block，漏积分与锁存。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
class Leaky(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.ws=torch.tensor(2.0)
    def forward(s,x,st,pp):
        p=torch.where(st>=0.65,torch.ones_like(st),torch.where(st<=0.35,torch.zeros_like(st),pp))
        return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p)),p
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(seed,gate,gran,r=0.35,K=5.0,lam=0.1):
    torch.manual_seed(seed); m=Leaky() if gate=='leaky' else Net()
    opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; st=torch.full((m.n,),0.5); A=[]; g=torch.Generator().manual_seed(seed+3)
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g); blk=[]
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            if gate=='leaky': logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            else: logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ph==1:
                    blk.append(acc)
                    if gran=='trial':
                        if gate=='latch':
                            e=int((1-ok).sum()); c=max(0.0,c+e-64*r)
                            if c>=64*K: p=1.0-p; c=0.0
                        else:
                            for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.ws*rv)
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
            if gate=='leaky': p=pp
            if ph==1 and gran=='block' and (bi+1)%B==0:
                bacc=float(np.mean(blk)); blk=[]
                with torch.no_grad():
                    if gate=='latch':
                        if bacc<0.5: c+=64
                        if c>=64*K: p=1.0-p; c=0.0
                    else:
                        st=(1-lam)*st+lam*torch.sigmoid(m.ws*(2*bacc-1))
    return float(np.mean(A))
for gate in ['leaky','latch']:
    for gran in ['block','trial']:
        v=[run(s,gate,gran) for s in range(3)]
        print(f'{gate:6s} {gran:6s} {np.mean(v):.3f} {[round(x,3) for x in v]}',flush=True)
