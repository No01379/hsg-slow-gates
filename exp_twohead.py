"""U5：双头基线。共享特征，两个读出头（规则A/B），同一计数器检测后切换。
若它 ≈ oracle，则'门是必需组件'不成立。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n)
        s.headA=nn.Linear(n,2,bias=False); s.headB=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,which):
        h=F.relu(s.fc1(x))
        return (s.headA(h) if which==0 else s.headB(h)),h
def run(seed,K=5):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    g=torch.Generator().manual_seed(seed+5); A=[]
    # 阶段0：两个头都训练（头A学规则A，头B学翻转后的标签）
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            which=0 if ph==0 else ((bi//B)%2)
            logits,_=m(X[idx],which); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    # 阶段1：只用共享特征 + 计数器检测后切头
    c=0.0; which=0; A=[]
    order=torch.randperm(len(Y),generator=g)
    for bi in range((len(Y)-64)//64):
        idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
        if (bi//B)%2: yb=1-yb
        logits,_=m(X[idx],which)
        with torch.no_grad():
            ok=(logits.argmax(1)==yb).float(); A.append(ok.mean().item())
            e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
            if c>=K*64: which=1-which; c=0.0
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
v=[run(s) for s in range(3)]
print(f'双头 + 同一计数器  精度 {np.mean(v):.3f}  {[round(x,3) for x in v]}')
print('对照：锁存 0.850 / oracle(知道边界) 0.921 / 无门控 0.473')
