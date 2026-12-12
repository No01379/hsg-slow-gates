"""③ 强 REINFORCE（带移动平均 baseline）vs 锁存，标量反馈下。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,mode,seed,lr=1e-2):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3); b=0.5
    # 阶段0：有标签训练
    for ep in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]
            loss=F.cross_entropy(m(X[idx],torch.zeros(m.n)),Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    for pr in m.fc1.parameters(): pr.requires_grad_(False)
    ropt=torch.optim.Adam(m.fc2.parameters(),lr=lr)
    order=torch.randperm(len(Y),generator=g)
    for bi in range((len(Y)-64)//64):
        idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
        if (bi//B)%2: yb=1-yb
        logits=m(X[idx],p)
        with torch.no_grad():
            ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
        if mode=='reinforce':
            dist=torch.distributions.Categorical(logits=logits)
            a=dist.sample(); adv=acc-b
            loss=-adv*dist.log_prob(a).sum()
            ropt.zero_grad(); loss.backward(); ropt.step()
            b=0.99*b+0.01*acc
        elif mode=='latch':
            with torch.no_grad():
                n=int((1-ok).sum()); c=max(0.0,c+n-64*0.35)
                if c>=64*2.0: p=1.0-p; c=0.0
        A.append(acc)
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print('③ 标量评估反馈（冻结特征，只更新读出层）')
for lr in [1e-3,1e-2,1e-1]:
    v=[run(X,Y,'reinforce',s,lr=lr) for s in range(3)]
    print(f'  REINFORCE+baseline lr={lr:g}  {np.mean(v):.3f}  {[round(x,3) for x in v]}')
v=[run(X,Y,'latch',s) for s in range(3)]
print(f'  锁存（对照）                {np.mean(v):.3f}')
