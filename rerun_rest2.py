"""统一协议重跑四组：四数据集 / 漏积分 / K 扫描 / 复合规则。
协议：无偏置读出，CUSUM r=0.35，K=2，B=40，无泄漏数据划分。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
def leakfree(X,y,ntot=40000,noise=0.15,seed=0):
    Xtr,_,ytr,_=train_test_split(X,y,test_size=0.3,stratify=y,random_state=seed)
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(Xtr),ntot)
    return (torch.from_numpy((Xtr[idx]+noise*rng.standard_normal((ntot,Xtr.shape[1]))).astype(np.float32)),
            torch.from_numpy(ytr[idx]))
def run(X,Y,mode,seed,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
print('=== ① 四数据集（3 种子，无泄漏）',flush=True)
sets=[]
d=load_digits(); m_=np.isin(d.target,(3,8)); sets.append(('digits 3v8',d.data[m_].astype(np.float32)/16.,(d.target[m_]==8).astype(np.int64)))
d=load_digits(); m_=np.isin(d.target,(0,1)); sets.append(('digits 0v1',d.data[m_].astype(np.float32)/16.,(d.target[m_]==1).astype(np.int64)))
b=load_breast_cancer(); sets.append(('breast cancer',b.data.astype(np.float32),b.target.astype(np.int64)))
w=load_wine(); mw=np.isin(w.target,(0,1)); sets.append(('wine',w.data[mw].astype(np.float32),(w.target[mw]==1).astype(np.int64)))
for tag,X0,y0 in [x for x in sets if x[0]=='wine']:
    for mode in ['none','latch']:
        v=[]
        for s in range(3):
            X,Y=leakfree(X0,y0,seed=s); v.append(run(X,Y,mode,s))
        print(f'  {tag:14s} {mode:6s} {np.mean(v):.3f}',flush=True)
print('=== ② K 扫描（3 种子）',flush=True)
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
Xm=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Ym=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
for K in [2,5,10,16]:
    v=[run(Xm,Ym,'latch',s,K=K) for s in range(3)]
    print(f'  K={K:2d} {np.mean(v):.3f}',flush=True)
