"""B3：主对照 10 种子逐种子记录 + 精确配对符号检验 + Holm 校正。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, itertools, csv, time
import hsg_twoalpha as T
torch.set_num_threads(4); B=40

class MLP(nn.Module):
    def __init__(s,n=64,mode='mlp'):
        super().__init__(); s.mode=mode; s.fc1=nn.Linear(64,n)
        if mode=='glu': s.gate=nn.Linear(64,n)
        if mode=='latch': s.alpha=torch.tensor(-2.0)
        s.fc2=nn.Linear(n,2); s.n=n
    def forward(s,x,a=0.0):
        u=s.fc1(x)
        if s.mode=='glu': u=u*torch.sigmoid(s.gate(x))
        return s.fc2(u*(1.0+a))

class LSTMGate(nn.Module):
    def __init__(s,h=16):
        super().__init__(); s.h=h; s.cell=nn.LSTMCell(2,h); s.out=nn.Linear(h,1)
    def init(s): return (torch.zeros(1,s.h),torch.zeros(1,s.h))
    def forward(s,acc,ap,st):
        h,c=s.cell(torch.tensor([[acc,ap]]),st)
        return -2.0*torch.sigmoid(s.out(h))[0,0],(h,c)

def run(X,Y,mode,seed):
    torch.manual_seed(seed); m=MLP(mode=mode); l=LSTMGate() if mode=='lstm' else None
    params=list(m.parameters())+(list(l.parameters()) if l else [])
    opt=torch.optim.Adam(params,lr=1e-3)
    p=torch.zeros(m.n); c=0.0; st=l.init() if l else None; ap=0.0; ac=0.5; A=[]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase)
        order=torch.randperm(len(X),generator=g); nb=(len(X)-64)//64
        step=10 if l else nb
        for w0 in range(0,nb,step):
            if l: st=(st[0].detach(),st[1].detach())
            lsum=0.0
            for bi in range(w0,min(w0+step,nb)):
                idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
                if phase==1 and (bi//B)%2: yb=1-yb
                if l:
                    a,stn=l(ac,ap,st); logits=m(X[idx],a)
                else:
                    logits=m(X[idx],(m.alpha*p) if m.mode=='latch' else 0.0)
                loss=F.cross_entropy(logits,yb); lsum=lsum+loss
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if m.mode=='latch' and phase==1:
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=5*64: p=1.0-p; c=0.0
                    if l: ac=acc
                    if phase==1: A.append(acc)
                if l: st=stn; ap=float(a.detach())
                if not l:
                    lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0)
                    opt.step(); opt.zero_grad(); lsum=0.0
            if l:
                lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    return float(np.mean(A))

X,Y=T.build()
res={}
for mode in ['mlp','glu','lstm','latch']:
    res[mode]=[run(X,Y,mode,s) for s in range(10)]
    print(mode, [round(x,3) for x in res[mode]])
with open('out/main_10seeds.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['model']+[f'seed{i}' for i in range(10)])
    for k,v in res.items(): w.writerow([k]+[round(x,4) for x in v])

def exact_signflip(d):
    d=np.asarray(d); obs=abs(d.mean()); n=len(d); cnt=0
    for signs in itertools.product([1,-1],repeat=n):
        if abs((d*np.array(signs)).mean())>=obs-1e-12: cnt+=1
    return cnt/2**n
base=np.array(res['latch'])
tests=[(m, exact_signflip(base-np.array(res[m]))) for m in ['mlp','glu','lstm']]
print('配对精确检验 p（未校正）:', [(m,round(p,4)) for m,p in tests])
# Holm
order=sorted(tests,key=lambda x:x[1]); m=len(order); adj={}
for i,(k,p) in enumerate(order):
    adj[k]=min(1.0, p*(m-i))
print('Holm 校正后:', [(k,round(adj[k],4)) for k in adj])
