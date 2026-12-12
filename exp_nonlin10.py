"""十类 + 两层非线性读出：固定掩码 vs 无门控。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4)
class Net2(nn.Module):
    def __init__(s,d=784,n=128,k=10):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,64); s.fc3=nn.Linear(64,k,bias=False); s.n=n
    def forward(s,x,p):
        h=F.relu(s.fc1(x))*(1.0-2.0*p)
        return s.fc3(F.relu(s.fc2(h)))
Xtr,Ytr,_,_=M.fetch()
X=torch.from_numpy(np.ascontiguousarray(Xtr.reshape(len(Xtr),-1)))
Y=torch.from_numpy(Ytr.astype(np.int64))
def run(mode,seed,epochs=2):
    torch.manual_seed(seed); m=Net2(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+3)
    mask=(torch.randint(0,2,(m.n,),generator=g)*2-1).float(); A=[]
    for ep in range(epochs):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            p=mask if mode=='fixed' else torch.zeros(m.n)
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad(): A.append((logits.argmax(1)==yb).float().mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
for mode in ['none','fixed']:
    v=[run(mode,s) for s in range(2)]
    print(f'{mode:6s} {np.mean(v):.3f} {[round(x,3) for x in v]}',flush=True)
