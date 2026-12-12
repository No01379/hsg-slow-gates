"""9B：真正随机的块长 U{20..60}，用切换点序列控制规则翻转。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4)
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def switches(nbatches,seed):
    rng=np.random.default_rng(seed); s=[]; t=0
    while t<nbatches:
        t+=int(rng.integers(20,61)); s.append(t)
    return set(s)
def run(seed,mode,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    nb=(len(Y)-64)//64; sw=switches(nb*3,seed); p=torch.zeros(m.n); c=0.0; A=[]; side=0
    g=torch.Generator().manual_seed(seed+3)
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g); side=0
        for bi in range(nb):
            if ph==1 and ph==1 and bi in sw: side=1-side
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and side: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ph==1:
                    if mode=='latch':
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
for mode in ['latch','none']:
    v=[run(s,mode) for s in range(3)]
    print(f'{mode:6s} {np.mean(v):.3f} {[round(x,3) for x in v]}',flush=True)
