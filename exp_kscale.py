"""验证：加入 r_ref 后必须按 K = T*(q-r) 重标定；并测冻结权重。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,r,K,seed,frozen=False,ro_lr=1e-3):
    torch.manual_seed(seed); m=Net(X.shape[1])
    opt=torch.optim.Adam([{'params':m.fc1.parameters(),'lr':1e-3},
                          {'params':m.fc2.parameters(),'lr':ro_lr}],lr=1e-3)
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
                    n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            if phase==1 and frozen:
                continue
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print(f"{'配置':>28} {'精度':>7}")
for r,K,tag in [(0.0,5.0,'r=0 K=5 (旧)'),(0.35,5.0,'r=0.35 K=5 (未重标定)'),
                (0.35,2.0,'r=0.35 K=2.0 (重标定)'),(0.35,1.5,'r=0.35 K=1.5')]:
    v=[run(X,Y,r,K,s) for s in range(3)]
    print(f'{tag:>28} {np.mean(v):7.3f}')
print()
for frozen in [False,True]:
    v=[run(X,Y,0.35,2.0,s,frozen=frozen) for s in range(3)]
    print(f'{"冻结权重" if frozen else "在线更新"} (r=.35,K=2)   {np.mean(v):7.3f}')
