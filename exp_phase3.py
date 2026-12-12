"""§5 相位实验：十类 MNIST，T 扫描 + 恢复曲线，3 种子。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4)
class Net(nn.Module):
    def __init__(s,d=784,n=128,k=10):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,k,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
Xtr,Ytr,_,_=M.fetch()
X=torch.from_numpy(np.ascontiguousarray(Xtr.reshape(len(Xtr),-1)))
Y=torch.from_numpy(Ytr.astype(np.int64))
def run(seed,T,epochs=2):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+3); gmask=torch.Generator().manual_seed(seed+7)
    mask=torch.ones(m.n); A=[]; since=[]; nstep=0
    for ep in range(epochs):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            if T is not None and nstep%T==0:
                mask=(torch.randint(0,2,(m.n,),generator=gmask)*2-1).float(); since=0
            idx=order[bi*64:(bi+1)*64]
            if T is None: p=torch.ones(m.n)          # 固定掩码
            else: p=mask
            logits=m(X[idx],p); loss=F.cross_entropy(logits,Y[idx])
            with torch.no_grad(): A.append((logits.argmax(1)==Y[idx]).float().mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
            nstep+=1
    return float(np.mean(A))
print('T-sweep (3 seeds)',flush=True)
for T in [1,5,20,80,160,None]:
    v=[run(s,T) for s in range(3)]
    print(f'T={T} acc {np.mean(v):.3f} {[round(x,3) for x in v]}',flush=True)
