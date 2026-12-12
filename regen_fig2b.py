"""图 2 双栏：上=逐 batch 精度，下=门状态 p 与慢状态 s；3 种子。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Leaky(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.ws=torch.tensor(2.0)
    def forward(s,x,st,pp):
        p=torch.where(st>=0.65,torch.ones_like(st),torch.where(st<=0.35,torch.zeros_like(st),pp))
        return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p)),p
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(seed,lam=0.1):
    torch.manual_seed(seed); m=Leaky(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); A=[];P=[];S=[]; g=torch.Generator().manual_seed(seed+3)
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.ws*rv)
                if ph==1:
                    A.append(ok.mean().item()); P.append(float(pp.mean())); S.append(float(st.mean()))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); p=pp
    return np.array(A),np.array(P),np.array(S)
runs=[run(s) for s in range(3)]
n=min(len(r[0]) for r in runs)
np.savez('out/fig2_traces.npz',A=np.array([r[0][:n] for r in runs]),
         P=np.array([r[1][:n] for r in runs]),S=np.array([r[2][:n] for r in runs]))
print('saved',n,'mean acc',np.mean([r[0].mean() for r in runs]))
