"""零泄漏数据流：先分层划分基础样本，再分别加噪。对比旧做法（全部重复加噪）。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(4); B=40
def old_build(seed=0,ntot=60000,noise=0.15):
    d=load_digits(); m=np.isin(d.target,(3,8))
    X=d.data[m].astype(np.float32)/16.; y=(d.target[m]==8).astype(np.int64)
    rng=np.random.default_rng(seed); rep=ntot//len(X)+1
    Xa=np.repeat(X,rep,0)[:ntot]+noise*rng.standard_normal((ntot,X.shape[1])).astype(np.float32)
    ya=np.repeat(y,rep)[:ntot]
    return torch.from_numpy(Xa),torch.from_numpy(ya)
def new_build(seed=0,ntot=60000,noise=0.15):
    d=load_digits(); m=np.isin(d.target,(3,8))
    X=d.data[m].astype(np.float32)/16.; y=(d.target[m]==8).astype(np.int64)
    Xtr,_,ytr,_=train_test_split(X,y,test_size=0.30,stratify=y,random_state=seed)
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(Xtr),ntot)
    Xa=Xtr[idx]+noise*rng.standard_normal((ntot,Xtr.shape[1])).astype(np.float32)
    return torch.from_numpy(Xa.astype(np.float32)),torch.from_numpy(ytr[idx])
class Net(nn.Module):
    def __init__(s,d=64,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,mode,seed):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*0.30)
                        if c>=64*5: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
for tag,build in [('旧（全部重复加噪）',old_build),('新（先划分再加噪）',new_build)]:
    X,Y=build()
    v0=[run(X,Y,'none',s) for s in range(3)]; v1=[run(X,Y,'latch',s) for s in range(3)]
    print(f'{tag}: 无门控 {np.mean(v0):.3f}  锁存 {np.mean(v1):.3f}')
