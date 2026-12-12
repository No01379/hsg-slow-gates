"""漏积分 2-周期 + 复合规则，统一协议（真实 MNIST 3v8，无偏置）。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
class Leaky(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False)
        s.w_s=torch.tensor(2.0); s.thon=0.65; s.thoff=0.35; s.n=n
    def gate(s,x,pp):
        return torch.where(x>=s.thon,torch.ones_like(x),torch.where(x<=s.thoff,torch.zeros_like(x),pp))
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p)),p
def leaky(seed,lam=0.1):
    torch.manual_seed(seed); m=Leaky(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); A=[]; g=torch.Generator().manual_seed(seed)
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
                if ph==1: A.append(ok.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); p=pp
    A=np.array(A); blk=[A[i*B:(i+1)*B].mean() for i in range(len(A)//B)]
    return float(A.mean()), float(np.std(blk))
print('=== ③ 漏积分 2-周期（3 种子）')
v=[leaky(s) for s in range(3)]
print(f'  精度 {np.mean([x[0] for x in v]):.3f} | 块间 SD {np.mean([x[1] for x in v]):.3f}')
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
def comp(seed,compound=False,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    perm=torch.randperm(784,generator=torch.Generator().manual_seed(99))
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone(); xb=X[idx]
            if phase==1 and (bi//B)%2:
                yb=1-yb
                if compound: xb=xb[:,perm]
            logits=m(xb,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
print('=== ④ 复合规则（3 种子）')
print(f'  纯反号 {np.mean([comp(s) for s in range(3)]):.3f} | 反号+特征置换 {np.mean([comp(s,True) for s in range(3)]):.3f}')
