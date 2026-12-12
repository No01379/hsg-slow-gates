"""实测各 K 下的失配错误率 q̂ 与恢复时间，检验 T=K/(q-r) 与 K 扫描的偏差来源。"""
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
def run(seed,K,r=0.35):
    torch.manual_seed(seed); m=Net(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+3)
    for phase in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            flipped=(phase==1 and (bi//B)%2)
            if flipped: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append((flipped,acc,(bi%B)))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    A=np.array([(f,a,int(o)) for f,a,o in A],dtype=float)
    # 失配块前 3 个 batch 的错误率（门尚未翻）
    early=A[(A[:,0]==1)&(A[:,2]<3)]
    q=1-early[:,1].mean() if len(early) else np.nan
    # 恢复时间：翻转块内首次连续3个batch准确率>0.9
    recs=[]
    for blk in range(len(A)//B):
        seg=A[blk*B:(blk+1)*B]
        hit=B
        for i in range(0,max(0,len(seg)-2)):
            if seg[i:i+3,1].mean()>0.9: hit=i; break
        recs.append(hit)
    return q, float(np.mean(recs)), float(A[:,1].mean())
print(f"{'K':>3} {'实测q̂':>7} {'预测T=K/(q-r)':>14} {'实测T':>6} {'精度':>6}")
for K in [2,5,10,16]:
    v=[run(s,K) for s in range(3)]
    q=np.mean([x[0] for x in v]); T=np.mean([x[1] for x in v]); a=np.mean([x[2] for x in v])
    print(f'{K:3d} {q:7.3f} {K/(q-0.35):14.1f} {T:6.1f} {a:6.3f}')
