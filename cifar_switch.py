"""③ 规模检验：CIFAR-10 猫狗二分类 + 规则切换（B=40）。无门控 vs 锁存。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, os, pickle, tarfile, urllib.request, time
torch.set_num_threads(2); B=40
P='data/cifar-10-batches-py'
if not os.path.isdir(P):
    u='https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'; p='data/cifar.tgz'
    os.makedirs('data',exist_ok=True)
    if not os.path.exists(p): urllib.request.urlretrieve(u,p)
    with tarfile.open(p) as t: t.extractall('data')
def load(f):
    with open(os.path.join(P,f),'rb') as fh:
        d=pickle.load(fh,encoding='bytes'); return d[b'data'],np.array(d[b'labels'])
Xs,Ys=[],[]
for i in range(1,6):
    x,y=load('data_batch_%d'%i); Xs.append(x); Ys.append(y)
X=np.concatenate(Xs); y=np.concatenate(Ys); m=np.isin(y,[3,5])
Xb=torch.from_numpy(X[m].reshape(-1,3,32,32).astype(np.float32)/255.)
Yb=torch.from_numpy((y[m]==5).astype(np.int64))
print('样本',len(Yb),'正类比例',float(Yb.float().mean()),flush=True)

class Net(nn.Module):
    def __init__(s,n=128):
        super().__init__()
        s.c1=nn.Conv2d(3,32,3,padding=1); s.c2=nn.Conv2d(32,64,3,padding=1)
        s.fc1=nn.Linear(64*8*8,n); s.fc2=nn.Linear(n,2); s.n=n; s.a=-2.0
    def forward(s,x,p):
        h=F.max_pool2d(F.relu(s.c1(x)),2); h=F.max_pool2d(F.relu(s.c2(h)),2)
        h=s.fc1(h.flatten(1)); return s.fc2((1.0+s.a*p)*F.relu(h))

def run(mode,seed,K=5):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+1)
    for phase in range(2):
        order=torch.randperm(len(Yb),generator=g)
        for bi in range((len(Yb)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Yb[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(Xb[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

t0=time.time()
for mode in ['none','latch']:
    v=[run(mode,s) for s in range(3)]
    print(f'{mode:6s} {np.mean(v):.4f}  {[round(x,3) for x in v]}  ({time.time()-t0:.0f}s)',flush=True)
