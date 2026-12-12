"""CIFAR 猫狗 + 规则切换，新 CUSUM 计数器（r_ref 可选），与无门控对比。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, os, pickle
torch.set_num_threads(4); B=40; P='data/cifar-10-batches-py'
def load(f):
    with open(os.path.join(P,f),'rb') as fh:
        d=pickle.load(fh,encoding='bytes'); return d[b'data'],np.array(d[b'labels'])
Xs,Ys=[],[]
for i in range(1,6):
    x,y=load('data_batch_%d'%i); Xs.append(x); Ys.append(y)
X=np.concatenate(Xs); y=np.concatenate(Ys); m=np.isin(y,[3,5])
Xb=torch.from_numpy(X[m].reshape(-1,3,32,32).astype(np.float32)/255.)
Yb=torch.from_numpy((y[m]==5).astype(np.int64))
class Net(nn.Module):
    def __init__(s,n=128):
        super().__init__(); s.c1=nn.Conv2d(3,32,3,padding=1); s.c2=nn.Conv2d(32,64,3,padding=1)
        s.fc1=nn.Linear(64*8*8,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0):
        h=F.max_pool2d(F.relu(s.c1(x)),2); h=F.max_pool2d(F.relu(s.c2(h)),2)
        return s.fc2((1.0-2.0*p)*F.relu(s.fc1(h.flatten(1))))
def run(mode,seed,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+1)
    for phase in range(2):
        order=torch.randperm(len(Yb),generator=g)
        for bi in range((len(Yb)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Yb[idx].clone()
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(Xb[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
for mode in ['none','latch']:
    v=[run(mode,s) for s in range(3)]
    print(f'{mode:6s} {np.mean(v):.4f} {[round(x,3) for x in v]}',flush=True)
