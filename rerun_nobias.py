"""无偏置(b_o=0)重跑：主对照10种子 + K扫描 + 无标签实验。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))
def run(X,Y,mode,seed,K=5,nolabel=False):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+7); q=[]
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p)
            if nolabel:
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if phase==1: A.append(acc); q.append(1-acc)
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                continue
            loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    A.append(acc); q.append(1-acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A)), float(np.mean(q)) if q else 0.0
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print("== 无偏置主对照（10 种子）")
for mode in ['none','latch']:
    r=[run(X,Y,mode,s) for s in range(10)]
    v=[x[0] for x in r]; print(f"  {mode:6s} {np.mean(v):.4f} ± {np.std(v,ddof=1):.4f}  {[round(x,3) for x in v]}")
print("== 无偏置 K 扫描（3 种子）")
for K in [2,5,10,16]:
    v=[run(X,Y,'latch',s,K=K) for s in range(3)]
    print(f"  K={K:2d} 精度 {np.mean([x[0] for x in v]):.3f} | 翻转期错误率 q={np.mean([x[1] for x in v]):.3f} | T≈K/q={K/np.mean([x[1] for x in v]):.1f}")
