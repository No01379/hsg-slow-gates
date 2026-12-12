"""图 9：十类四种门控状态，3 种子，保存每条件精度。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json
import hsg_mnist as M
torch.set_num_threads(4)
class Net(nn.Module):
    def __init__(s,d=784,n=128,k=10):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,k,bias=False); s.n=n
    def forward(s,x,p): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
Xtr,Ytr,_,_=M.fetch()
X=torch.from_numpy(np.ascontiguousarray(Xtr.reshape(len(Xtr),-1)))
Y=torch.from_numpy(Ytr.astype(np.int64))
def run(mode,seed,epochs=2):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+3)
    mask_fixed=(torch.randint(0,2,(m.n,),generator=g)*2-1).float(); A=[]
    for ep in range(epochs):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if mode=='none': p=torch.zeros(m.n)
            elif mode=='uniform': p=torch.ones(m.n)
            elif mode=='fixed': p=mask_fixed
            else: p=(torch.randint(0,2,(m.n,),generator=g)*2-1).float()
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad(): A.append((logits.argmax(1)==yb).float().mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
res={}
for mode in ['none','uniform','fixed','resample']:
    v=[run(mode,s) for s in range(3)]
    res[mode]=v; print(mode,round(np.mean(v),3),flush=True)
json.dump(res,open('out/fig9_new.json','w'))
