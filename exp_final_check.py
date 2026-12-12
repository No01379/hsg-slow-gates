"""决定性检验：正确 CUSUM 的锁存 vs 调参无门控，同一协议。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,mode,seed,ro_lr=1e-3,r=0.30,K=5):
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
                    if mode=='latch':
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print('真实 MNIST 3v8，同协议')
for tag,mode,lr in [('无门控 lr1e-3','none',1e-3),('无门控 lr1e-1','none',1e-1),('锁存(CUSUM r=0.30)','latch',1e-3)]:
    v=[run(X,Y,mode,s,ro_lr=lr) for s in range(3)]
    print(f'  {tag:22s} {np.mean(v):.3f}  {[round(x,3) for x in v]}')
