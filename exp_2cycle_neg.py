"""§4 2-周期实验，按修正后的符号约定（w_s<0：出错开门）重跑。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=64,ws=-2.0):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False)
        s.w_s=nn.Parameter(torch.full((n,),ws)); s.a=-2.0
        s.th_on=nn.Parameter(torch.full((n,),0.65)); s.th_off=nn.Parameter(torch.full((n,),0.35)); s.n=n
    def gate(s,x,pp):
        ph=torch.where(x>=s.th_on,torch.ones_like(x),torch.where(x<=s.th_off,torch.zeros_like(x),pp))
        mid=.5*(s.th_on+s.th_off); sur=torch.sigmoid((x-mid)/.05); return ph.detach()+sur-sur.detach()
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x))),p
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
accs=[]; per=[]
for seed in range(3):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); lam=0.1; g=torch.Generator().manual_seed(seed); A=[]
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
                if ph==1: A.append(ok.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); p=pp
    A=np.array(A); accs.append(A.mean())
    per.append([round(float(A[i*B:(i+1)*B].mean()),2) for i in range(len(A)//B)][:8])
print('漏积分（w_s<0，出错开门）总精度', round(float(np.mean(accs)),3), [round(float(a),3) for a in accs])
print('逐块:', per[0])
