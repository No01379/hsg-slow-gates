"""三组强化实验：
 A. 主对照 10 种子 + 95% CI
 B. 二维规则变化（标签反转 + 特征块交换）——检验"表达力=1 bit"
 C. 长时程稳定性（10 epoch ≈ 230 次切换）
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_twoalpha as T
torch.set_num_threads(4); B=40

class MLP(nn.Module):
    def __init__(s,n=64,mode='mlp'):
        super().__init__(); s.mode=mode; s.fc1=nn.Linear(64,n)
        if mode=='glu': s.gate=nn.Linear(64,n)
        if mode=='latch': s.alpha=nn.Parameter(torch.tensor(-2.0))
        s.fc2=nn.Linear(n,2); s.n=n
    def forward(s,x,alpha=0.0):
        u=s.fc1(x)
        if s.mode=='glu': u=u*torch.sigmoid(s.gate(x))
        return s.fc2(u*(1.0+alpha))

class LSTMGate(nn.Module):
    def __init__(s,h=16):
        super().__init__(); s.h=h; s.cell=nn.LSTMCell(2,h); s.out=nn.Linear(h,1)
    def init(s): return (torch.zeros(1,s.h), torch.zeros(1,s.h))
    def forward(s,acc,ap,st):
        h,c=s.cell(torch.tensor([[acc,ap]]),st)
        return -2.0*torch.sigmoid(s.out(h))[0,0],(h,c)

def run_baseline(X,Y,mode,seed,epochs=(1,1)):
    torch.manual_seed(seed); m=MLP(mode=mode); l=LSTMGate() if mode=='lstm' else None
    params=list(m.parameters())+(list(l.parameters()) if l else [])
    opt=torch.optim.Adam(params,lr=1e-3)
    p=torch.zeros(m.n); c=0.0; st=l.init() if l else None; ap=0.0; acc_prev=0.5; A=[]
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
                    alpha,stn=l(acc_prev,ap,st); logits=m(X[idx],alpha)
                else:
                    mod=(m.alpha*p) if m.mode=='latch' else 0.0
                    logits=m(X[idx],mod)
                loss=F.cross_entropy(logits,yb); lsum=lsum+loss
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if m.mode=='latch' and phase==1:
                        c=max(0.0,c+int((1-ok).sum())-(64 if int((1-ok).sum())==0 else 0))
                        if c>=5*64: p=1.0-p; c=0.0
                    if l: acc_prev=acc
                    if phase==1: A.append(acc)
                if l:
                    st=stn; ap=float(alpha.detach())
                if not l:
                    lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0)
                    opt.step(); opt.zero_grad(); lsum=0.0
            if l:
                lsum.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    return float(np.mean(A))

def run_latch_long(X,Y,seed,epochs=10):
    torch.manual_seed(seed); m=MLP(mode='latch'); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; per=[]
    for phase in range(2):
        for ep in range(epochs if phase==1 else 1):
            g=torch.Generator().manual_seed(seed*100+ep)
            order=torch.randperm(len(X),generator=g); A=[]
            for bi in range((len(X)-64)//64):
                idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
                if phase==1 and (bi//B)%2: yb=1-yb
                logits=m(X[idx],m.alpha*p); loss=F.cross_entropy(logits,yb)
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                    if phase==1:
                        e=int((1-ok).sum())
                        c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=5*64: p=1.0-p; c=0.0
                        A.append(acc)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
            if phase==1: per.append(float(np.mean(A)))
    return per

def run_compound(X,Y,seed,compound=False):
    """compound=True 时，规则变化同时反转标签并交换特征两半。"""
    torch.manual_seed(seed); m=MLP(mode='latch'); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]
    Xs=torch.cat([X[:,32:],X[:,:32]],dim=1)
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase)
        order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            flip=(phase==1 and (bi//B)%2==1)
            xb=Xs[idx] if (flip and compound) else X[idx]
            if flip: yb=1-yb
            logits=m(xb,m.alpha*p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    e=int((1-ok).sum())
                    c=max(0.0,c+e-(64 if e==0 else 0))
                    if c>=5*64: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

if __name__=='__main__':
    t0=time.time(); X,Y=T.build()
    print("== A. 主对照 10 种子")
    res={}
    for mode in ['mlp','glu','lstm','latch']:
        v=[run_baseline(X,Y,mode,s) for s in range(10)]
        res[mode]=v
        m_=np.mean(v); sd=np.std(v,ddof=1); ci=2.262*sd/np.sqrt(10)
        print(f"  {mode:6s} {m_:.3f} ± {ci:.3f} (95% CI)  sd={sd:.3f}")
    base=res['latch']
    for mode in ['mlp','glu','lstm']:
        d=np.array(base)-np.array(res[mode])
        print(f"  paired diff latch-{mode}: {d.mean():+.3f} (min {d.min():+.3f})")
    print("== B. 二维规则变化")
    one=[run_compound(X,Y,s,False) for s in range(3)]
    two=[run_compound(X,Y,s,True) for s in range(3)]
    print(f"  一维(仅反转) {np.mean(one):.3f} | 二维(反转+特征交换) {np.mean(two):.3f}")
    print("== C. 长时程 10 epoch")
    per=np.mean([run_latch_long(X,Y,s) for s in range(2)],axis=0)
    print("  逐 epoch:", [round(x,3) for x in per])
    print(f"  首末差 {per[-1]-per[0]:+.3f}  总耗时 {time.time()-t0:.0f}s")
