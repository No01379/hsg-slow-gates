"""统一协议 K 扫描：r=0.35，无偏置，记录 T 实测、q̂、精度，供 Table 6 与 Figure 4。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, csv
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
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            fl=(ph==1 and (bi//B)%2)
            if fl: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ph==1:
                    n=int((1-ok).sum()); c=max(0.0,c+n-64*r)
                    if c>=64*K: p=1.0-p; c=0.0
                    A.append((fl,acc,bi%B))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    A=np.array(A,dtype=float)
    q=1-A[(A[:,0]==1)&(A[:,2]<3)][:,1].mean()
    rec=[]
    for blk in range(len(A)//B):
        seg=A[blk*B:(blk+1)*B]; hit=B
        for i in range(max(0,len(seg)-2)):
            if seg[i:i+3,1].mean()>0.9: hit=i; break
        rec.append(hit)
    return q,float(np.mean(rec)),float(A[:,1].mean())
rows=[]
for K in [2,3,5,8,10,16,20]:
    v=[run(s,K) for s in range(3)]
    q=np.mean([x[0] for x in v]); T=np.mean([x[1] for x in v]); a=np.mean([x[2] for x in v])
    rows.append((K,round(q,3),round(T,1),round(K/(q-0.35),1),round(a,3)))
    print(f'K={K:2d} q̂={q:.3f} T实测={T:.1f} T预测={K/(q-0.35):.1f} Acc={a:.3f}',flush=True)
with open('out/ksweep_v2.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['K','qhat','T_measured','T_predicted','accuracy']); w.writerows(rows)
print('saved out/ksweep_v2.csv')
