"""补齐：调参无门控 / flip-oracle / reset-oracle / 双头，各 5 种子。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
class TwoHead(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.hA=nn.Linear(n,2,bias=False); s.hB=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,which):
        h=F.relu(s.fc1(x)); return s.hA(h) if which==0 else s.hB(h)
def run(X,Y,mode,seed,ro_lr=1e-3):
    torch.manual_seed(seed)
    if mode=='head':
        m=TwoHead(X.shape[1])
    else:
        m=Net(X.shape[1])
    if mode=='head':
        groups=[{'params':m.fc1.parameters(),'lr':1e-3},
                {'params':list(m.hA.parameters())+list(m.hB.parameters()),'lr':ro_lr}]
    else:
        groups=[{'params':m.fc1.parameters(),'lr':1e-3},
                {'params':m.fc2.parameters(),'lr':ro_lr}]
    opt=torch.optim.Adam(groups,lr=1e-3)
    p=torch.zeros(m.n); A=[]; g=torch.Generator().manual_seed(seed+3); which=0; pending=False; globals()['_c']=0.0; globals()['_c']=0.0
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            flip=(phase==1 and (bi//B)%2)
            if flip: yb=1-yb
            if pending:
                nn.init.normal_(m.fc2.weight,0,0.05); pending=False
            if mode=='head':
                logits=m(X[idx],which)
            else:
                logits=m(X[idx],p)
            loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
            if phase==1:
                if mode=='flip_oracle' and bi>0 and bi%B==0: p=1.0-p
                if mode=='head':
                    c_=globals().get('_c',0.0)
                    n=int((1-ok).sum()); c_=max(0.0,c_+n-64*0.35)
                    if c_>=64*2.0: which=1-which; c_=0.0
                    globals()['_c']=c_
                if mode=='reset_oracle' and bi>0 and bi%B==0: pending=True
                if mode=='reset_det':
                    c_=globals().get('_c',0.0); n=int((1-ok).sum()); c_=max(0.0,c_+n-64*0.35)
                    if c_>=64*2.0: pending=True; c_=0.0
                    globals()['_c']=c_
                A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
for tag,mode,lr in [('重置(检测器驱动)','reset_det',1e-3)]:
    v=[run(X,Y,mode,s,ro_lr=lr) for s in range(5)]
    print(f'{tag:22s} {np.mean(v):.3f} ± {np.std(v,ddof=1):.3f}  {[round(x,3) for x in v]}',flush=True)
