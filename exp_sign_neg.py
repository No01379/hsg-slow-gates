"""查证：漏积分门的状态 p 与准确率是正相关还是负相关。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import hsg_mnist as M
torch.set_num_threads(4); B=40
class NetA(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False)
        s.w_s=nn.Parameter(torch.zeros(n)-2.0,requires_grad=False); s.a=-2.0
        s.th_on=nn.Parameter(torch.full((n,),0.6)); s.th_off=nn.Parameter(torch.full((n,),0.4)); s.n=n
    def gate(s,x,pp):
        ph=torch.where(x>=s.th_on,torch.ones_like(x),torch.where(x<=s.th_off,torch.zeros_like(x),pp))
        mid=.5*(s.th_on+s.th_off); sur=torch.sigmoid((x-mid)/.05); return ph.detach()+sur-sur.detach()
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x))),p
Xtr,Ytr,_,_=M.fetch()
mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
torch.manual_seed(0)
m=NetA(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
st=torch.full((m.n,),0.5); p=torch.zeros(m.n); lam=0.1
accs=[];pmeans=[];sm=[];g=torch.Generator().manual_seed(0)
for ph in range(2):
    order=torch.randperm(len(X),generator=g)
    for bi in range((len(X)-64)//64):
        idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
        if ph==1 and (bi//B)%2: yb=1-yb
        logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
        with torch.no_grad():
            ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
            for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
            if ph==1: accs.append(acc); pmeans.append(pp.mean().item()); sm.append(st.mean().item())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        p=pp
accs=np.array(accs); pm=np.array(pmeans); s_=np.array(sm)
print(f"w_s 固定值 {m.w_s.mean().item():.3f}（初值 +2.0）")
print(f"corr(门开比例 p, 准确率) = {np.corrcoef(pm,accs)[0,1]:+.3f}")
print(f"corr(s, 准确率)          = {np.corrcoef(s_,accs)[0,1]:+.3f}")
print(f"准确率高时 p 平均值 {pm[accs>accs.mean()].mean():.3f} | 准确率低时 {pm[accs<=accs.mean()].mean():.3f}")
