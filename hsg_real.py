"""真实数据（未做噪声增广）：MNIST 3 vs 8，原始 28x28 图像。
检验'把 1797 张图用噪声灌到 6 万'这个做法是否影响结论。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_mnist as M
torch.set_num_threads(4); B=40

class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))

def run(X,Y,mode,seed,K=5):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase); order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

Xtr,Ytr,_,_=M.fetch()
for pair in [(3,8),(0,1)]:
    m=np.isin(Ytr,pair)
    X=torch.from_numpy(np.ascontiguousarray(Xtr[m].reshape(int(m.sum()),-1)))
    Y=torch.from_numpy((Ytr[m]==pair[1]).astype(np.int64))
    print(f"== MNIST {pair[0]} vs {pair[1]}：真实样本 {len(X)} 张，无增广")
    for mode in ['none','latch']:
        v=[run(X,Y,mode,s) for s in range(3)]
        print(f"   {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
