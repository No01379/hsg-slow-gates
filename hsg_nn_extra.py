"""为投 Neural Networks 补的实验：
 A. 四个数据集（digits 3v8、digits 0v1、breast cancer、wine）
 B. 非线性读出层（两层 MLP）——检验 Lemma 1 的线性假设
 C. 二值输出 LSTM 控制器（最强的可学对照）
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
import hsg_twoalpha as T
torch.set_num_threads(4); B=40

def aug(X,y,n=60000,noise=0.35,seed=0):
    X=(X-X.mean(0))/(X.std(0)+1e-6)
    rng=np.random.default_rng(seed); rep=n//len(X)+1
    Xa=np.repeat(X,rep,0)[:n]; ya=np.repeat(y,rep)[:n]
    Xa=Xa+noise*rng.standard_normal(Xa.shape).astype(np.float32)
    return torch.from_numpy(Xa.astype(np.float32)),torch.from_numpy(ya.astype(np.int64))

def data_digits(pair):
    d=load_digits(); m=np.isin(d.target,pair)
    X=d.data[m].astype(np.float32)/16.0
    y=(d.target[m]==pair[1]).astype(np.int64)
    return aug(X,y,noise=0.15)
def data_bc():
    d=load_breast_cancer(); return aug(d.data.astype(np.float32),d.target.astype(np.int64))
def data_wine():
    d=load_wine(); y=(d.target==0).astype(np.int64); return aug(d.data.astype(np.float32),y)

class Net(nn.Module):
    def __init__(s,d_in,n=64,nl=False):
        super().__init__(); s.fc1=nn.Linear(d_in,n)
        if nl: s.fc2=nn.Linear(n,n); s.fc3=nn.Linear(n,2); s.nl=True
        else: s.fc2=nn.Linear(n,2); s.nl=False
        s.alpha=torch.tensor(-2.0); s.n=n
    def forward(s,x,p):
        h=(1.0+s.alpha*p)*F.relu(s.fc1(x))
        if s.nl: h=F.relu(s.fc2(h))
        return (s.fc3(h) if s.nl else s.fc2(h))

class BinLSTM(nn.Module):
    def __init__(s,d_in,n=64,h=16):
        super().__init__(); s.fc1=nn.Linear(d_in,n); s.out=nn.Linear(n,2); s.n=n
        s.cell=nn.LSTMCell(2,h); s.head=nn.Linear(h,1); s.h=h
    def init(s): return (torch.zeros(1,s.h),torch.zeros(1,s.h))
    def forward(s,x,p):
        return s.out((1.0-2.0*p)*F.relu(s.fc1(x)))

def run(X,Y,mode,seed,nl=False,K=5):
    torch.manual_seed(seed); d_in=X.shape[1]
    m=Net(d_in,nl=nl); lstm=BinLSTM(d_in) if mode=='binlstm' else None
    params=list(m.parameters())+(list(lstm.parameters()) if lstm else [])
    opt=torch.optim.Adam(params,lr=1e-3)
    p=torch.zeros(m.n); c=0.0; st=lstm.init() if lstm else None; ap=0.0; ac=0.5; A=[]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase)
        order=torch.randperm(len(X),generator=g); nb=(len(X)-64)//64
        step=10 if lstm else nb
        for w0 in range(0,nb,step):
            if lstm: st=(st[0].detach(),st[1].detach())
            lsum=0.0
            for bi in range(w0,min(w0+step,nb)):
                idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
                flip=(phase==1 and (bi//B)%2==1)
                if flip: yb=1-yb
                if lstm:
                    h,cc=lstm.cell(torch.tensor([[ac,ap]]),st); stn=(h,cc); g_=torch.sigmoid(lstm.head(h))[0,0]
                    pv=(g_>0.5).float(); pv=pv+(g_-g_.detach())
                    logits=m(X[idx],pv)
                else:
                    logits=m(X[idx],p)
                loss=F.cross_entropy(logits,yb); lsum=lsum+loss
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if mode=='latch' and phase==1:
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    if lstm: ac=acc
                    if phase==1: A.append(acc)
                if lstm: st=stn; ap=float(pv.detach().mean())
                if not lstm:
                    lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0)
                    opt.step(); opt.zero_grad(); lsum=0.0
            if lstm:
                lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    return float(np.mean(A))

if __name__=='__main__':
    t0=time.time()
    ds={'digits 3v8':data_digits((3,8)),'digits 0v1':data_digits((0,1)),
        'breast cancer':data_bc(),'wine':data_wine()}
    print('== A. 四个数据集（3 种子）')
    print(f"{'dataset':16s} {'no gate':>8s} {'latch':>8s}")
    for name,(X,Y) in ds.items():
        ng=np.mean([run(X,Y,'none',s) for s in range(3)])
        la=np.mean([run(X,Y,'latch',s) for s in range(3)])
        print(f"{name:16s} {ng:8.3f} {la:8.3f}")
    print('== B. 非线性读出层（digits 3v8, 3 种子）')
    X,Y=ds['digits 3v8']
    print(f"  no gate {np.mean([run(X,Y,'none',s,nl=True) for s in range(3)]):.3f} | "
          f"latch {np.mean([run(X,Y,'latch',s,nl=True) for s in range(3)]):.3f}")
    print('== C. 二值输出 LSTM 控制器（digits 3v8, 3 种子）')
    print(f"  {np.mean([run(X,Y,'binlstm',s) for s in range(3)]):.3f}")
    print(f"总耗时 {time.time()-t0:.0f}s")
