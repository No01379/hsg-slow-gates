"""① 无标签适应：部署阶段拿不到标签，只有一个批级标量奖励。
对比：冻结 / 策略梯度(REINFORCE) / 锁存门 / oracle 翻转。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.a=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x)))

def run(X,Y,mode,seed,epochs=2):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    # 阶段0：有标签，正常训练
    g=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order=torch.randperm(len(X),generator=g)
        for i in range((len(X)-64)//64):
            idx=order[i*64:(i+1)*64]
            loss=F.cross_entropy(m(X[idx],torch.zeros(m.n)),Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    # 冻住特征，只允许读出层/门控适应
    for pr in m.fc1.parameters(): pr.requires_grad_(False)
    ropt=torch.optim.Adam(m.fc2.parameters(),lr=1e-2)
    p=torch.zeros(m.n); c=0.0; A=[]; first=[]
    order=torch.randperm(len(X),generator=g); nb=(len(X)-64)//64
    blk_acc={}
    for bi in range(nb):
        idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
        flipped=(bi//B)%2==1
        if flipped: yb=1-yb
        logits=m(X[idx],p)
        with torch.no_grad():
            ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
        blk=bi//B; blk_acc.setdefault(blk,[]).append(acc); A.append(acc)
        if mode=='reinforce':
            # 只有批级标量奖励：REINFORCE on 读出层
            dist=torch.distributions.Categorical(logits=logits)
            a=dist.sample()
            lp=dist.log_prob(a).sum()
            loss=-(acc)*lp          # 奖励=本批准确率（标量，无标签）
            ropt.zero_grad(); loss.backward(); ropt.step()
        elif mode=='latch':
            e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
            if c>=5*64: p=1.0-p; c=0.0
        elif mode=='oracle':
            if bi%B==0 and bi>0: p=1.0-p
    per=[float(np.mean(v)) for k,v in sorted(blk_acc.items())]
    return float(np.mean(A)), per

Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
print(f"样本 {len(Y)}，阶段0 有标签，阶段1 只有批级标量奖励")
for mode in ['frozen','reinforce','latch','oracle']:
    res=[run(X,Y,mode,s) for s in range(3)]
    acc=np.mean([r[0] for r in res])
    print(f"  {mode:10s} 精度 {acc:.3f}  逐块 {[round(x,2) for x in res[0][1]][:8]}")
