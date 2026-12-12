"""长程稳定性：统一协议跑 10 个 epoch，记录每 epoch 精度。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=128):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False); s.n=n
    def forward(s,x,p=0.0): return s.fc2(F.relu(s.fc1(x))*(1.0-2.0*p))
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
def run(seed,epochs=10,r=0.35,K=2.0):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; per=[]; g=torch.Generator().manual_seed(seed+3); bi=0
    for ph in range(2):
        for ep in range(epochs if ph==1 else 2):
            order=torch.randperm(len(Y),generator=g); A=[]
            for k in range((len(Y)-64)//64):
                idx=order[k*64:(k+1)*64]; yb=Y[idx].clone()
                if ph==1 and (bi//B)%2: yb=1-yb
                logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
                with torch.no_grad():
                    ok=(logits.argmax(1)==yb).float(); A.append(ok.mean().item())
                    if ph==1:
                        n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                        if c>=64*K: p=1.0-p; c=0.0
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); bi+=1
            if ph==1: per.append(float(np.mean(A)))
    return per
v=[run(s) for s in range(5)]
for i,ep in enumerate(v):
    print(f'seed{i}:', ' '.join(f'{x:.3f}' for x in ep), '| drift', round(ep[-1]-ep[0],3))
import numpy as np
allm=np.mean(v,axis=0); print('mean',' '.join(f'{x:.3f}' for x in allm),'| range',round(allm.min(),3),round(allm.max(),3),'| drift',round(allm[-1]-allm[0],3))
