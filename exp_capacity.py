"""容量实验：3 类任务，同样的检测器，比较「对角符号门」与「logits 置换门」。
两者都给 oracle（知道何时切换、哪个置换），只测表达能力。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, itertools
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128,k=3):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,k,bias=False); s.n=n; s.k=k
    def forward(s,x,p): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))

def run(X,Y,perms,seed,mode):
    """mode='sign': 全局反号；mode='perm': logits 右乘置换矩阵"""
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); g=torch.Generator().manual_seed(seed+3); A=[]
    P={i:torch.eye(3)[list(perm)] for i,perm in enumerate(perms)} if perms else None
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            blk=bi//B
            if phase==1 and blk>0:
                if mode=='sign' and blk%2: yb=(yb+1)%3               # 循环置换，符号门无法表达
                if mode=='perm': yb=torch.tensor([list(perms[blk%len(perms)]).index(int(v)) for v in yb])
            logits=m(X[idx],p)
            loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                if phase==1: A.append(ok.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))
Xtr,Ytr,_,_=M.fetch()
mm=np.isin(Ytr,(0,1,2)); X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy(Ytr[mm].astype(np.int64))
print(f"3 类任务，样本 {len(Y)}")
print("== 对角符号门（可表达的只有全局反号=互换）")
v=[run(X,Y,None,s,'sign') for s in range(3)]; print("   ",round(float(np.mean(v)),3),[round(float(x),3) for x in v])
print("== logits 置换门（6 种置换全可表达）")
perms=list(itertools.permutations(range(3)))
v2=[run(X,Y,perms,s,'perm') for s in range(3)]; print("   ",round(float(np.mean(v2)),3),[round(float(x),3) for x in v2])
