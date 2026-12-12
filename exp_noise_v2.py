"""奖励噪声鲁棒性：统一协议，锁存 vs 无门控。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(seed,noise,mode,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ph==1:
                    if mode=='latch':
                        e=ok.clone()
                        flip=torch.rand(len(e),generator=g)<noise
                        e[flip]=1-e[flip]
                        n=int((1-e).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
print(f"{'噪声':>5} {'无门控':>7} {'锁存':>7}")
for nz in [0.0,0.1,0.3]:
    v0=[run(s,nz,'none') for s in range(3)]; v1=[run(s,nz,'latch') for s in range(3)]
    print(f'{nz:5.1f} {np.mean(v0):7.3f} {np.mean(v1):7.3f}')
