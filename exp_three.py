"""三项补实验：① GLU/LSTM 同等调参 ② 无切换流误报率 ③ 强 REINFORCE。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class MLP(nn.Module):
    def __init__(s,d=784,n=128,mode='mlp'):
        super().__init__(); s.mode=mode; s.fc1=nn.Linear(d,n)
        if mode=='glu': s.g=nn.Linear(d,n)
        s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0):
        u=F.relu(s.fc1(x))
        if s.mode=='glu': u=u*torch.sigmoid(s.g(x))
        return s.fc2(u*(1.0-2.0*p))
class LSTMG(nn.Module):
    def __init__(s,h=16):
        super().__init__(); s.h=h; s.cell=nn.LSTMCell(2,h); s.out=nn.Linear(h,1)
    def init(s): return (torch.zeros(1,s.h),torch.zeros(1,s.h))
    def step(s,a,st):
        h,c=s.cell(torch.tensor([[a,0.0]]),st); return -2.0*torch.sigmoid(s.out(h))[0,0],(h,c)

def run_sup(X,Y,mode,seed,lr_latch=1e-3,r=0.35,K=2.0,switch=True):
    torch.manual_seed(seed); m=MLP(mode=mode if mode!='lstm' else 'mlp'); g_=LSTMG() if mode=='lstm' else None
    params=list(m.parameters())+(list(g_.parameters()) if g_ else [])
    opt=torch.optim.Adam(params,lr=lr_latch)
    p=torch.zeros(m.n); c=0.0; st=g_.init() if g_ else None; A=[]; flips=0
    g=torch.Generator().manual_seed(seed+3)
    for phase in range(2):
        order=torch.randperm(len(X),generator=g); nb=(len(X)-64)//64
        step=10 if g_ else nb
        for w0 in range(0,nb,step):
            if g_: st=(st[0].detach(),st[1].detach())
            lsum=0.0
            for bi in range(w0,min(w0+step,nb)):
                idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
                if switch and phase==1 and (bi//B)%2: yb=1-yb
                if g_:
                    a,stn=g_.step(0.0,st); logits=m(X[idx],a/2.0)
                else:
                    logits=m(X[idx],p)
                loss=F.cross_entropy(logits,yb); lsum=lsum+loss
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if mode=='latch' and phase==1:
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0; flips+=1
                    if phase==1: A.append(acc)
                if g_: st=stn
                if not g_:
                    lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad(); lsum=0.0
            if g_:
                lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    return float(np.mean(A)), flips

Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))

print('=== ① GLU / LSTM 同等调参（3 种子，lr 网格）',flush=True)
for mode in ['glu','lstm']:
    for lr in [1e-3,1e-2,1e-1]:
        v=[run_sup(X,Y,mode,s,lr_latch=lr)[0] for s in range(3)]
        print(f'  {mode:5s} lr={lr:g}  {np.mean(v):.3f}  {[round(x,3) for x in v]}',flush=True)

print('=== ② 无切换流的误报率（规则不变，统计翻转次数）',flush=True)
for K in [2,5,10]:
    fl=[]; ac=[]
    for s in range(3):
        a,f=run_sup(X,Y,'latch',s,K=K,switch=False); fl.append(f); ac.append(a)
    print(f'  K={K:2d}  误翻 {np.mean(fl):.1f} 次/epoch  精度 {np.mean(ac):.3f}',flush=True)
