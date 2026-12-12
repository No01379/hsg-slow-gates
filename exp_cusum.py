"""修正后的计数器：标准 CUSUM，参考值 r（样本级）。
c += n_t - 64*r ；零假设漂移 64(q0-r) < 0 当 r > q0。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,r,K=5,seed=0):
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
                    n=int((1-ok).sum())
                    c=max(0.0,c+n-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print('数字集 3v8（q0≈0.01, 失配时 q≈0.8）')
print(f"{'r':>5} {'预测 T=K/(q-r)':>15} {'实测精度':>9}")
for r in [0.0,0.2,0.4,0.6]:
    T=5/(0.8-r) if r<0.8 else float('inf')
    v=[run(X,Y,r,s) for s in range(2)]
    print(f"{r:5.2f} {T:15.1f} {np.mean(v):9.3f}")
