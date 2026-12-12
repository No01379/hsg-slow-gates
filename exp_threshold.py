"""检验模型预测：迟滞带越窄，漏积分门越容易振荡。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=64,thon=0.65,thoff=0.35):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False)
        s.w_s=torch.tensor(2.0); s.register_buffer('thon',torch.full((n,),thon))
        s.register_buffer('thoff',torch.full((n,),thoff)); s.n=n
    def gate(s,x,pp):
        return torch.where(x>=s.thon,torch.ones_like(x),torch.where(x<=s.thoff,torch.zeros_like(x),pp))
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p)),p
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(thon,thoff,seed):
    torch.manual_seed(seed); m=Net(thon=thon,thoff=thoff); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); lam=0.1; g=torch.Generator().manual_seed(seed); A=[];P=[]
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
                if ph==1: A.append(ok.mean().item()); P.append(pp.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); p=pp
    A=np.array(A);P=np.array(P)
    k=len(A)//2
    return float(A[k:].mean()), int(np.sum(np.abs(np.diff(P[k:]))>0.1)), float(P[k:].mean())
print(f"{'迟滞带':>12} {'精度':>6} {'翻转次数':>8} {'门开比例':>8}")
for thon,thoff,name in [(0.65,0.35,'宽 0.30'),(0.75,0.55,'中 0.20'),(0.80,0.60,'窄 0.20')]:
    r=[run(thon,thoff,s) for s in range(2)]
    print(f"{name:>12} {np.mean([x[0] for x in r]):6.3f} {int(np.mean([x[1] for x in r])):8d} {np.mean([x[2] for x in r]):8.2f}")
