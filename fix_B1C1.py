"""B1：更强的 LSTM 控制器；C1：非线性读出层下"吸收"是否仍成立。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_mnist as M
torch.set_num_threads(4); B=40

# ---------- B1 ----------
class LSTMGate(nn.Module):
    def __init__(s,h=64):
        super().__init__(); s.h=h; s.cell=nn.LSTMCell(4,h); s.head=nn.Linear(h,1)
    def init(s): return (torch.zeros(1,s.h),torch.zeros(1,s.h))
class NetB(nn.Module):
    def __init__(s,d_in=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d_in,n); s.fc2=nn.Linear(n,2); s.n=n
    def forward(s,x,a): return s.fc2((1.0+a)*F.relu(s.fc1(x)))

def run_B1(X,Y,seed,hid=64,epochs=5,lr=3e-3,win=20):
    torch.manual_seed(seed); m=NetB(X.shape[1]); l=LSTMGate(hid)
    opt=torch.optim.Adam(list(m.parameters())+list(l.parameters()),lr=lr)
    st=l.init(); hist=[0.5,0.5,0.5,0.5]; A=[]; g=torch.Generator().manual_seed(seed+1)
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        nb=(len(Y)-64)//64
        reps=epochs if phase==1 else 1
        for ep in range(reps):
            for w0 in range(0,nb,win):
                st=(st[0].detach(),st[1].detach()); lsum=0.0
                for bi in range(w0,min(w0+win,nb)):
                    idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
                    if phase==1 and (bi//B)%2: yb=1-yb
                    h,cc=l.cell(torch.tensor([hist]),st); stn=(h,cc)
                    a=-2.0*torch.sigmoid(l.head(h))[0,0]
                    logits=m(X[idx],a); loss=F.cross_entropy(logits,yb); lsum=lsum+loss
                    with torch.no_grad():
                        acc=(logits.argmax(1)==yb).float().mean().item()
                        hist=(hist[1:]+[acc]); 
                        if phase==1: A.append(acc)
                    st=stn
                lsum.backward(); torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(l.parameters()),1.0)
                opt.step(); opt.zero_grad()
    return float(np.mean(A))

# ---------- C1 ----------
class NetNL(nn.Module):
    def __init__(s,n=128):
        super().__init__(); s.fc1=nn.Linear(784,n); s.fc2=nn.Linear(n,n); s.fc3=nn.Linear(n,10); s.n=n
    def forward(s,x,p):
        return s.fc3(F.relu(s.fc2((1.0-2.0*p)*F.relu(s.fc1(x)))))

def run_C1(X,Y,mode,seed,ep=3):
    torch.manual_seed(seed); m=NetNL(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n) if mode!='fixed' else torch.ones(m.n); A=[]
    for ep_ in range(ep):
        g=torch.Generator().manual_seed(seed*10+ep_); order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]
            logits=m(X[idx],p); loss=F.cross_entropy(logits,Y[idx])
            with torch.no_grad(): A.append((logits.argmax(1)==Y[idx]).float().mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

Xtr,Ytr,_,_=M.fetch()
mm=np.isin(Ytr,(3,8))
Xb=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Yb=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print("== B1 强化的 LSTM 控制器（hid=64, win=20, 5 epoch, lr=3e-3）")
v=[run_B1(Xb,Yb,s) for s in range(3)]
print(f"   acc {np.mean(v):.3f}  {[round(x,3) for x in v]}")

n=50000
X10=torch.from_numpy(np.ascontiguousarray(Xtr[:n].reshape(n,-1))); Y10=torch.from_numpy(Ytr[:n])
print("== C1 非线性读出层（10 类）")
for mode in ['none','fixed']:
    v=[run_C1(X10,Y10,mode,s) for s in range(3)]
    print(f"   {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
