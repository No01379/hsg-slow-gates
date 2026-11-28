"""器件非理想性注入：α 偏差 / 翻转随机 / 阈值漂移 / 状态读噪声。
真实 MNIST 3v8，n=128，K=5，B=40，3 种子。单因素 + 组合条件。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_mnist as M
torch.set_num_threads(4); B=40

class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n
    def forward(s,x,p,alpha):
        return s.fc2((1.0+alpha*p)*F.relu(s.fc1(x)))

def run(X,Y,seed,alpha=-2.0,pflip=1.0,K=5,qnoise=0.0):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+3)
    p=torch.zeros(m.n); c=0.0; A=[]
    for phase in range(2):
        order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p,alpha); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                    if c>=K*64:
                        if torch.rand(1,generator=g).item()<pflip:
                            p=1.0-p; c=0.0
                        # 翻转失败：计数器停在阈值，下一试次重试
                    if qnoise>0 and torch.rand(1,generator=g).item()<qnoise:
                        p=1.0-p
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

Xtr,Ytr,_,_=M.fetch()
mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print(f"真实样本 {len(X)}")
def show(tag, vals, pred):
    v=[run(X,Y,s,**vals) for s in range(3)]
    print(f"  {tag:34s} {np.mean(v):.3f} ± {np.std(v,ddof=1):.3f}   预测 {pred}")
print("== 单因素：增益偏差 α（理想 −2）")
for a in [-2.0,-1.9,-1.8,-2.2]:
    show(f"alpha={a}", dict(alpha=a), "0.875")
print("== 单因素：翻转成功率")
for pf in [1.0,0.95,0.90,0.80]:
    show(f"p_flip={pf}", dict(pflip=pf), "0.875")
print("== 单因素：阈值漂移 K（预测随 K 变）")
for K in [4,5,6]:
    show(f"K={K}", dict(K=K), f"{1-K/40:.3f}")
print("== 单因素：门控状态读噪声")
for q in [0.0,0.01,0.05]:
    show(f"q_noise={q}", dict(qnoise=q), "0.875")
print("== 组合：全部非理想性同时出现")
show("alpha=-1.9, pflip=.95, q=.01", dict(alpha=-1.9,pflip=0.95,qnoise=0.01), "0.875")
