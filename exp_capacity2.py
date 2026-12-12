"""容量实验 v2：3 类任务，规则每块按置换 π 变化。
门若能在输出上施加 π^{-1}，固定网络即可应对外部规则变化。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, itertools
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128,k=3):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,k,bias=False); s.n=n; s.k=k
    def forward(s,x,p): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))

def run(X,Y,mode,seed,perms,pi=None):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); g=torch.Generator().manual_seed(seed+3); A=[]
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            blk=bi//B
            gate_op=None
            if phase==1 and blk>0:
                pi_t=perms[blk%len(perms)]                 # 外部规则：标签按 π 重排
                yb=torch.tensor([pi_t[int(v)] for v in yb])
                gate_op=pi_t                                # 门若能施加 π^{-1} 就恢复
            z=m(X[idx],p)
            if mode=='perm' and gate_op is not None:
                inv=[0]*3
                for k,v in enumerate(gate_op): inv[v]=k
                z=z[:,inv]                                  # 输出列置换 = 施加 π^{-1}
            loss=F.cross_entropy(z,yb)
            with torch.no_grad():
                ok=(z.argmax(1)==yb).float()
                if phase==1: A.append(ok.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch()
mm=np.isin(Ytr,(0,1,2)); X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy(Ytr[mm].astype(np.int64))
perms=list(itertools.permutations(range(3)))
print(f"3 类任务，样本 {len(Y)}，规则每 {B} 块按置换变化（6 种循环）")
v=[run(X,Y,'sign',s,perms) for s in range(3)]
print(f"  符号门（只能全局反号） {np.mean(v):.3f}  {[round(x,3) for x in v]}")
v=[run(X,Y,'perm',s,perms) for s in range(3)]
print(f"  置换门（输出列置换）   {np.mean(v):.3f}  {[round(x,3) for x in v]}")
