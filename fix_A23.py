"""A2: 定期重训基线；A3: 标准非平稳基准（Rotated / Permuted MNIST）。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, math
import hsg_mnist as M
torch.set_num_threads(4); B=40

class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))

def rot_all(Xi, degs):
    out={}
    for d in degs:
        th=math.radians(d); c,s_=math.cos(th),math.sin(th)
        theta=torch.tensor([[[c,-s_,0.],[s_,c,0.]]]).repeat(Xi.shape[0],1,1)
        g=F.affine_grid(theta,Xi.shape,align_corners=False)
        out[d]=F.grid_sample(Xi,g,align_corners=False).reshape(Xi.shape[0],-1)
    return out

def run(Xs, Y, mode, seed, K=5, retrain_steps=30):
    """Xs: 单个张量（无漂移）或 dict（角度/perm 索引）
       mode: none / latch / retrain"""
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]
    keys=sorted(Xs.keys()) if isinstance(Xs,dict) else None
    g=torch.Generator().manual_seed(seed+7)
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            blk=bi//B
            if keys is not None:
                xb=Xs[keys[blk%len(keys)]][idx]          # A3：逐阶段换域
            else:
                xb=Xs[idx]
                if phase==1 and blk%2: yb=1-yb            # 规则反转
            # A2：块首重训读出层
            if mode=='retrain' and phase==1 and bi%B==0 and bi>0:
                nn.init.normal_(m.fc2.weight,0,0.05); nn.init.zeros_(m.fc2.bias)
                for _ in range(retrain_steps):
                    j=torch.randint(0,len(Y),(256,),generator=g)
                    xb2 = (Xs[keys[(blk-1)%len(keys)]][j] if keys is not None else Xs[j])
                    yb2 = Y[j].clone()
                    if keys is None and (blk-1)%2: yb2=1-yb2
                    l=F.cross_entropy(m(xb2,p),yb2)
                    opt.zero_grad(); l.backward(); opt.step()
            logits=m(xb,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

Xtr,Ytr,_,_=M.fetch()
mm=np.isin(Ytr,(3,8))
Xi=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),1,28,28)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
Xflat=Xi.reshape(len(Xi),-1)
print(f"样本 {len(Y)} | B={B}")
print("== A3-1 旋转 MNIST（角度逐块变化）")
Xr=rot_all(Xi,[0,20,40,60])
for mode in ['none','latch','retrain']:
    v=[run(Xr,Y,mode,s) for s in range(3)]
    print(f"   {mode:8s} {np.mean(v):.3f}")
print("== A3-2 置换 MNIST（像素随机置换逐块变化）")
rng=np.random.default_rng(0)
Xp={i: Xflat[:, torch.from_numpy(rng.permutation(784))] for i in range(4)}
for mode in ['none','latch','retrain']:
    v=[run(Xp,Y,mode,s) for s in range(3)]
    print(f"   {mode:8s} {np.mean(v):.3f}")
print("== A2 定期重训 vs 锁存（标签反转任务）")
for mode in ['none','latch','retrain']:
    v=[run(Xflat,Y,mode,s) for s in range(3)]
    print(f"   {mode:8s} {np.mean(v):.3f}")
