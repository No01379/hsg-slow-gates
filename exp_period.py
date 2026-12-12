"""② 修正版：振荡周期应满足 T ≈ 2·t_fall = 2·ln((s_hi-s_lo)/(θ-s_lo))/λ。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))

def trace(X,Y,lam,seed,epochs=2,w_s=2.0,thon=0.6,thoff=0.4):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed); p=torch.zeros(m.n); s=torch.full((m.n,),0.5); A=[]
    for phase in range(epochs):
        order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                for rv in (ok*2-1): s=(1-lam)*s+lam*torch.sigmoid(torch.tensor(w_s)*rv)
                p=torch.where(s>=thon,torch.ones_like(p),torch.where(s<=thoff,torch.zeros_like(p),p))
                if phase==1: A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return np.array(A)

def period(a):
    a=a-a.mean(); f=np.fft.rfft(a); mag=np.abs(f); mag[0]=0
    k=int(np.argmax(mag)); return len(a)/k if k>0 else np.nan

Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print(f"{'λ':>6} {'预测 2/λ':>9} {'实测周期':>9}")
for lam in [0.02,0.05,0.1,0.2,0.4]:
    T=period(trace(X,Y,lam,0))
    print(f"{lam:6.2f} {2.0/lam:9.1f} {T:9.1f}")
