"""K 敏感性 @ 高 q0：给流标签加噪抬高基础错误率，测误翻次数。
理论预测：q0 > r_ref(0.35) 时零假设漂移转正，必然误翻。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,eps,K,seed,r=0.35):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+3)
    for ep in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]
            loss=F.cross_entropy(m(X[idx],torch.zeros(m.n)),Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    p=torch.zeros(m.n); c=0.0; flips=0; A=[]
    order=torch.randperm(len(Y),generator=g)
    for bi in range((len(Y)-64)//64):
        idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
        mask=torch.rand(len(yb),generator=g)<eps
        yb[mask]=1-yb[mask]
        with torch.no_grad():
            logits=m(X[idx],p); ok=(logits.argmax(1)==yb).float()
            A.append(ok.mean().item())
            n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
            if c>=64*K: p=1.0-p; c=0.0; flips+=1
    return float(np.mean(A)), flips
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print(f'r_ref=0.35 固定；q0 由标签噪声抬高')
print(f"{'标签噪声':>8} {'实测q0':>7} {'K':>3} {'误翻':>5} {'精度':>6}")
for eps in [0.05,0.15,0.30,0.45]:
    for K in [2,5,10]:
        r=[run(X,Y,eps,K,s) for s in range(2)]
        q0=1-np.mean([x[0] for x in r])
        print(f"{eps:8.2f} {q0:7.3f} {K:3d} {np.mean([x[1] for x in r]):5.1f} {np.mean([x[0] for x in r]):6.3f}")
