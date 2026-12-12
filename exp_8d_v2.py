"""8D 重跑：原始 CNN / Attn 架构（8x8 digits），统一协议（无泄漏、无偏置、CUSUM r=0.35 K=2）。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(4); B=40
class CNN(nn.Module):
    def __init__(s,n=64):
        super().__init__(); s.c1=nn.Conv2d(1,16,3,padding=1); s.c2=nn.Conv2d(16,32,3,padding=1)
        s.fc=nn.Linear(32*2*2,n); s.out=nn.Linear(n,2,bias=False); s.n=n; s.alpha=-2.0
    def forward(s,x,p=0.0):
        h=x.view(-1,1,8,8); h=F.max_pool2d(F.relu(s.c1(h)),2); h=F.max_pool2d(F.relu(s.c2(h)),2)
        return s.out((1.0+s.alpha*p)*F.relu(s.fc(h.flatten(1))))
class Attn(nn.Module):
    def __init__(s,n=64,d=32,heads=4):
        super().__init__(); s.emb=nn.Linear(8,d); s.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        s.ffn=nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,d))
        s.n1=nn.LayerNorm(d); s.n2=nn.LayerNorm(d); s.fc=nn.Linear(d,n)
        s.out=nn.Linear(n,2,bias=False); s.n=n; s.alpha=-2.0
    def forward(s,x,p=0.0):
        t=s.emb(x.view(-1,8,8)); a,_=s.attn(t,t,t); t=s.n1(t+a); t=s.n2(t+s.ffn(t))
        return s.out((1.0+s.alpha*p)*F.relu(s.fc(t.mean(1))))
def build(seed,ntot=40000,noise=0.15):
    d=load_digits(); m=np.isin(d.target,(3,8))
    X=d.data[m].astype(np.float32)/16.; y=(d.target[m]==8).astype(np.int64)
    Xtr,_,ytr,_=train_test_split(X,y,test_size=0.3,stratify=y,random_state=seed)
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(Xtr),ntot)
    return (torch.from_numpy((Xtr[idx]+noise*rng.standard_normal((ntot,64))).astype(np.float32)),
            torch.from_numpy(ytr[idx]))
def run(X,Y,arch,seed,mode,r=0.35,K=2.0):
    torch.manual_seed(seed); m=CNN() if arch=='cnn' else Attn()
    opt=torch.optim.Adam(m.parameters(),lr=1e-3)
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
                    if mode=='latch':
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
for arch in ['cnn','attn']:
    for mode in ['none','latch']:
        v=[]
        for s in range(3):
            X,Y=build(s); v.append(run(X,Y,arch,s,mode))
        print(f'{arch:5s} {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}',flush=True)
