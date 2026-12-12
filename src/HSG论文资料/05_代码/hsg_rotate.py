"""真实非平稳：旋转 MNIST（角度按阶段变化）。
对照：同一数据、同一协议下的标签反转（门控可表达）vs 旋转（门控不可表达）。
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, math
import hsg_mnist as M
torch.set_num_threads(4); B=40

class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))

def rot(Ximg, deg):
    th=math.radians(deg); c,s_=math.cos(th),math.sin(th)
    theta=torch.tensor([[[c,-s_,0.0],[s_,c,0.0]]],dtype=torch.float32).repeat(Ximg.shape[0],1,1)
    grid=F.affine_grid(theta,Ximg.shape,align_corners=False)
    return F.grid_sample(Ximg,grid,align_corners=False)

def run(Xs,Y,mode,seed,kind,K=5):
    """kind='flip' 反转标签；kind='rot' 每次换旋转角度。Xs 为 {angle: tensor} 或单张量"""
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase); order=torch.randperm(Y.shape[0],generator=g)
        for bi in range((Y.shape[0]-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            blk=bi//B
            if kind=='flip':
                xb=Xs[0][idx]
                if phase==1 and blk%2: yb=1-yb
            else:
                angs=[0,20,40,60]; a=angs[blk%4]
                xb=Xs[a][idx]
            logits=m(xb,p); loss=F.cross_entropy(logits,yb)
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
mm=np.isin(Ytr,(3,8))
Xi=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),1,28,28)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
Xs={a:rot(Xi,a).reshape(len(Xi),-1) for a in [0,20,40,60]}
print(f"真实样本 {len(Y)}，阶段长度 {B} batch")
print("== 标签反转（门控可表达）")
for mode in ['none','latch']:
    v=[run(Xs,Y,mode,s,kind='flip') for s in range(3)]
    print(f"   {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
print("== 旋转（门控不可表达）")
for mode in ['none','latch']:
    v=[run(Xs,Y,mode,s,kind='rot') for s in range(3)]
    print(f"   {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
