"""主对照表重跑：MLP / GLU / LSTM / 锁存(修正CUSUM)，10 种子，统一无偏置。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, csv
import hsg_mnist as M
torch.set_num_threads(4); B=40
class MLP(nn.Module):
    def __init__(s,d=784,n=128,mode='mlp'):
        super().__init__(); s.mode=mode; s.fc1=nn.Linear(d,n)
        if mode=='glu': s.g=nn.Linear(d,n)
        s.fc2=nn.Linear(n,2,bias=False); s.n=n; s.a=-2.0
    def forward(s,x,p=0.0):
        u=F.relu(s.fc1(x))
        if s.mode=='glu': u=u*torch.sigmoid(s.g(x))
        return s.fc2(u*(1.0+s.a*p))
class LSTMGate(nn.Module):
    def __init__(s,h=16):
        super().__init__(); s.h=h; s.cell=nn.LSTMCell(2,h); s.out=nn.Linear(h,1)
    def init(s): return (torch.zeros(1,s.h),torch.zeros(1,s.h))
    def forward(s,a,ap,st):
        h,c=s.cell(torch.tensor([[a,ap]]),st); return -2.0*torch.sigmoid(s.out(h))[0,0],(h,c)
def run(X,Y,mode,seed,r=0.35,K=2.0):
    torch.manual_seed(seed); m=MLP(mode=mode); l=LSTMGate() if mode=='lstm' else None
    params=list(m.parameters())+(list(l.parameters()) if l else [])
    opt=torch.optim.Adam(params,lr=1e-3)
    p=torch.zeros(m.n); c=0.0; st=l.init() if l else None; ac=0.5; A=[]
    g=torch.Generator().manual_seed(seed+3)
    for phase in range(2):
        order=torch.randperm(len(X),generator=g); nb=(len(X)-64)//64; step=10 if l else nb
        for w0 in range(0,nb,step):
            if l: st=(st[0].detach(),st[1].detach())
            lsum=0.0
            for bi in range(w0,min(w0+step,nb)):
                idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
                if phase==1 and (bi//B)%2: yb=1-yb
                if l: a,stn=l(ac,0.0,st); logits=m(X[idx],0.0)+0.0; logits=m.fc2((1+a)*F.relu(m.fc1(X[idx])))
                else: logits=m(X[idx],p) if mode=='latch' else m(X[idx],0.0)
                loss=F.cross_entropy(logits,yb); lsum=lsum+loss
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if mode=='latch' and phase==1:
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                    if l: ac=acc
                    if phase==1: A.append(acc)
                if l: st=stn
                if not l:
                    lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad(); lsum=0.0
            if l:
                lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
res={}
for mode in ['mlp','glu','lstm','latch']:
    v=[run(X,Y,mode,s) for s in range(10)]
    res[mode]=v
    print(f'{mode:6s} {np.mean(v):.4f} ± {np.std(v,ddof=1):.4f}  {[round(x,3) for x in v]}',flush=True)
with open('out/main_10seeds_v2.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['model']+[f'seed{i}' for i in range(10)])
    for k,v in res.items(): w.writerow([k]+[round(x,4) for x in v])
print('saved out/main_10seeds_v2.csv')
