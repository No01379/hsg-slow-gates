"""A2 补强：更强的"无门控"对手——块首重置读出层、或提高读出层学习率。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))

def run(X,Y,mode,seed,readout_lr=1e-3,K=5):
    torch.manual_seed(seed); m=Net()
    opt=torch.optim.Adam([{'params':m.fc1.parameters(),'lr':1e-3},
                          {'params':m.fc2.parameters(),'lr':readout_lr}],lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+7)
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            if mode=='reset' and phase==1 and bi%B==0 and bi>0:
                nn.init.normal_(m.fc2.weight,0,0.05); nn.init.zeros_(m.fc2.bias)
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print(f"样本 {len(Y)}")
for tag,md,lr in [('no gate, lr 1e-3','none',1e-3),('no gate, lr 1e-2','none',1e-2),
                  ('no gate, lr 1e-1','none',1e-1),('readout reset per block','reset',1e-3),
                  ('latch (ours)','latch',1e-3)]:
    v=[run(X,Y,md,s,readout_lr=lr) for s in range(3)]
    print(f"  {tag:26s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
