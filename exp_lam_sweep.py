"""② 解析预测的检验：漏积分速率 λ 决定是否出现 2-周期。
预测：s 从上界落到 θ_off 的时间 t_fall = (1/λ)·ln((s_hi-s_lo)/(θ_off-s_lo))。
若 t_fall > B，门在一个块内翻不过来 -> 隔块翻转（2-周期）。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))

def run(X,Y,lam,seed,w_s=2.0,thon=0.6,thoff=0.4,epochs=2,verbose=False):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed)
    p=torch.zeros(m.n); s=torch.full((m.n,),0.5)
    for phase in range(epochs):
        order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            flip=(phase>=1 and (bi//B)%2==1)
            if flip: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): s=(1-lam)*s+lam*torch.sigmoid(torch.tensor(w_s)*rv)
                p=torch.where(s>=thon,torch.ones_like(p),torch.where(s<=thoff,torch.zeros_like(p),p))
                if phase>=1: 
                    if verbose: pass
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    # 测量：阶段1 的逐块精度
    accs=[]
    for bi in range((len(X)-64)//64):
        idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
        if (bi//B)%2==1: yb=1-yb
        with torch.no_grad():
            ok=(m(X[idx],p).argmax(1)==yb).float().mean().item()
        accs.append(ok)
    blocks=[np.mean(accs[i*B:(i+1)*B]) for i in range(len(accs)//B)]
    return float(np.mean(accs)), [round(b,2) for b in blocks]

Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
shi, slo, thoff = 0.881, 0.119, 0.4
print(f"预测: t_fall = (1/λ)·ln(({shi}-{slo})/({thoff}-{slo})) = {(1.0)*np.log((shi-slo)/(thoff-slo)):.2f}/λ")
print(f"B = {B} -> 临界 λ* = {np.log((shi-slo)/(thoff-slo))/B:.4f}")
print()
print(f"{'λ':>7} {'预测 t_fall':>11} {'精度':>7}  逐块模式")
for lam in [0.005,0.01,0.015,0.02,0.025,0.05,0.1]:
    tfall=np.log((shi-slo)/(thoff-slo))/lam
    a,bl=run(X,Y,lam,0)
    verdict='块内适应' if tfall<B else ('临界' if tfall<2*B else '隔块翻转')
    print(f"{lam:7.3f} {tfall:11.1f} {a:7.3f}  {verdict:8s} {bl[:8]}")
