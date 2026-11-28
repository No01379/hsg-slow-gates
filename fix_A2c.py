"""关键对照：检测到切换之后，'翻转符号' vs '重置读出层'。两者用同一个检测器。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))

def run(X,Y,mode,seed,K=5):
    """mode: none / latch（翻符号） / cdet_reset（同一检测器 + 重置读出） / reset_oracle（知道边界）"""
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+7); pending=False
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            flip=(phase==1 and (bi//B)%2)
            if flip: yb=1-yb
            if pending:
                nn.init.normal_(m.fc2.weight,0,0.05); nn.init.zeros_(m.fc2.bias); pending=False
            if mode=='reset_oracle' and phase==1 and bi%B==0 and bi>0:
                nn.init.normal_(m.fc2.weight,0,0.05); nn.init.zeros_(m.fc2.bias)
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1 and mode in ('latch','cdet_reset'):
                    e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                    if c>=K*64:
                        c=0.0
                        if mode=='latch': p=1.0-p
                        else:
                            pending=True
                if phase==1: A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
for tag,md in [('no gate','none'),('latch: flip sign','latch'),
               ('same detector + reset readout','cdet_reset'),('oracle reset (knows B)','reset_oracle')]:
    v=[run(X,Y,md,s) for s in range(3)]
    print(f"  {tag:32s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
