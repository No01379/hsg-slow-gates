"""Heart Disease (Cleveland)：热身用训练集，适应与评估用**留出集**。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
torch.set_num_threads(2); B=20
d=fetch_openml('heart-statlog',version=1,as_frame=False,parser='liac-arff')
X=pd.DataFrame(np.asarray(d.data))
for c in X.columns:
    if X[c].dtype==object or str(X[c].dtype).startswith('cat'):
        X[c]=X[c].astype('category').cat.codes
X=X.apply(pd.to_numeric,errors='coerce')
X=X.fillna(X.median()).values.astype(np.float32)
y=np.array([1 if str(v).strip()=='present' else 0 for v in np.asarray(d.target)],dtype=np.int64)
print('样本',len(y),'特征',X.shape[1],'正类比例',round(float(y.mean()),3),flush=True)
class Net(nn.Module):
    def __init__(s,d,n=32):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
def run(seed,mode,ro_lr=1e-3,r=0.5,K=2.0,epochs=30):
    torch.manual_seed(seed)
    Xtr,Xva,ytr,yva=train_test_split(X,y,test_size=0.3,stratify=y,random_state=seed)
    sc=StandardScaler().fit(Xtr)
    Xtr=torch.from_numpy(sc.transform(Xtr).astype(np.float32)); ytr=torch.from_numpy(ytr)
    Xva=torch.from_numpy(sc.transform(Xva).astype(np.float32)); yva=torch.from_numpy(yva)
    m=Net(X.shape[1]); opt=torch.optim.Adam([{'params':m.fc1.parameters(),'lr':1e-3},
                                             {'params':m.fc2.parameters(),'lr':ro_lr}],lr=1e-3)
    g=torch.Generator().manual_seed(seed); msz=32
    # 热身：训练集
    for ep in range(epochs):
        order=torch.randperm(len(Xtr),generator=g)
        for bi in range(len(Xtr)//msz):
            idx=order[bi*msz:(bi+1)*msz]
            loss=F.cross_entropy(m(Xtr[idx],torch.zeros(m.n)),ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    # 适应：留出集上做规则翻转，指标在留出集上算
    p=torch.zeros(m.n); c=0.0; A=[]; flips=0
    for ep in range(epochs):
        order=torch.randperm(len(Xva),generator=g)
        for bi in range(len(Xva)//msz):
            idx=order[bi*msz:(bi+1)*msz]; yb=yva[idx].clone()
            if (bi//B)%2: yb=1-yb
            logits=m(Xva[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); A.append(ok.mean().item())
                if mode=='latch':
                    n=int((1-ok).sum()); c=max(0.0,c+n-msz*r)
                    if c>=msz*K: p=1.0-p; c=0.0; flips+=1
            opt.zero_grad(); loss.backward(); opt.step()
    return float(np.mean(A)),flips
t0=time.time()
for tag,mode,lr in [('no gate (default)','none',1e-3),('no gate (tuned)','none',1e-1),
                    ('latch lr=1e-3','latch',1e-3),('latch lr=1e-1','latch',1e-1)]:
    r=[run(s,mode,ro_lr=lr) for s in range(5)]
    v=[x[0] for x in r]; f=[x[1] for x in r]
    print(f'{tag:20s} {np.mean(v):.3f} ± {np.std(v,ddof=1):.3f} flips {np.mean(f):.1f} {[round(x,3) for x in v]}',flush=True)
print(f'耗时 {time.time()-t0:.0f}s')
