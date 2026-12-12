"""图5 轨迹（K=5,20）与块长扫描（B=20,80），各 3 种子。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4)
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(seed,K,B,r=0.35):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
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
                    n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append((acc,bi%B))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    A=np.array(A,dtype=float)
    prof=[A[A[:,1]==t][:,0].mean() for t in range(B)]
    return float(A[:,0].mean()), prof
for K in [5,20]:
    v=[run(s,K,40) for s in range(3)]
    print(f'K={K:2d} acc {np.mean([x[0] for x in v]):.3f}  trial-profile[0:3] {[round(p,2) for p in v[0][1][:3]]}',flush=True)
for B,K in [(20,2.5),(80,10)]:
    v=[run(s,int(K),B) for s in range(3)]
    print(f'B={B} K={int(K)} acc {np.mean([x[0] for x in v]):.3f} {[round(x[0],3) for x in v]}',flush=True)
