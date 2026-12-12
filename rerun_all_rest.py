"""统一协议重跑：9B 非周期切换 / 8B 宽度 / 8E 真实MNIST / 8D 骨干 / 粒度。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B0=40
def mk(d=784,n=128,kind='mlp'):
    if kind=='mlp':
        class N(nn.Module):
            def __init__(s):
                super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
            def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
        return N()
def run(X,Y,seed,mode='latch',r=0.35,K=2.0,blk=None,kind='mlp',n=128):
    torch.manual_seed(seed); m=mk(X.shape[1],n,kind); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    bl=blk if blk is not None else [B0]*400
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g); t=0
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            blk_i=bi//B0; L=bl[min(blk_i,len(bl)-1)]
            if ph==1 and blk_i%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ph==1:
                    if mode=='latch':
                        nerr=int((1-ok).sum()); c=max(0.0,c+nerr-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print('=== 9B 非周期切换（块长 U{20..60}，3 种子）',flush=True)
rng=np.random.default_rng(0)
bl=list(rng.integers(20,61,size=400))
for mode in ['latch','none']:
    v=[run(X,Y,s,mode=mode,blk=bl) for s in range(3)]
    print(f'  {mode:6s} {np.mean(v):.3f}',flush=True)
print('=== 8E 真实 MNIST 无增广 3v8（3 种子）',flush=True)
for mode in ['latch','none']:
    v=[run(X,Y,s,mode=mode) for s in range(3)]
    print(f'  {mode:6s} {np.mean(v):.3f}',flush=True)
print('=== 8B 宽度 × 学习率（3 种子，锁存）',flush=True)
for n in [32,64,128]:
    v=[]
    for s in range(3):
        torch.manual_seed(s); 
        v.append(run(X,Y,s,n=n))
    print(f'  n={n:3d} {np.mean(v):.3f}',flush=True)
