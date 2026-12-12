"""重画 Figure 2：上panel准确率，下panel门状态与慢状态。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import hsg_mnist as M
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':10,
 'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8.5,'axes.edgecolor':'#333'})
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,d=784,n=64):
        super().__init__(); s.fc1=nn.Linear(d,n); s.fc2=nn.Linear(n,2,bias=False)
        s.w_s=nn.Parameter(torch.full((n,),2.0)); s.a=-2.0
        s.th_on=nn.Parameter(torch.full((n,),0.65)); s.th_off=nn.Parameter(torch.full((n,),0.35)); s.n=n
    def gate(s,x,pp):
        ph=torch.where(x>=s.th_on,torch.ones_like(x),torch.where(x<=s.th_off,torch.zeros_like(x),pp))
        mid=.5*(s.th_on+s.th_off); sur=torch.sigmoid((x-mid)/.05); return ph.detach()+sur-sur.detach()
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2((1.0+s.a*p)*F.relu(s.fc1(x))),p
Xtr,Ytr,_,_=M.fetch(); mm=np.isin(Ytr,(3,8))
X=torch.from_numpy(np.ascontiguousarray(Xtr[mm].reshape(int(mm.sum()),-1)))
Y=torch.from_numpy((Ytr[mm]==8).astype(np.int64))
ACC=[];PM=[];SM=[]
for seed in range(3):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); lam=0.1; g=torch.Generator().manual_seed(seed)
    a=[];pm=[];sm=[]
    for ph in range(2):
        order=torch.randperm(len(Y),generator=g)
        for bi in range((len(Y)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx].clone()
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,pp=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
                if ph==1: a.append(ok.mean().item()); pm.append(pp.mean().item()); sm.append(st.mean().item())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); p=pp
    ACC.append(a); PM.append(pm); SM.append(sm)
L=min(min(map(len,ACC)),600)
acc=np.array([x[:L] for x in ACC]); pm=np.array([x[:L] for x in PM]); sm=np.array([x[:L] for x in SM])
fig,ax=plt.subplots(2,1,figsize=(8.6,4.8),sharex=True,gridspec_kw={'height_ratios':[2,1.2]})
mu,sd=acc.mean(0),acc.std(0)
ax[0].plot(mu,color='#d1453b',lw=1.0,label='batch accuracy (mean of 3 seeds)')
ax[0].fill_between(range(L),mu-sd,mu+sd,alpha=.22,color='#d1453b',label='± sd')
ax[0].set_ylabel('accuracy'); ax[0].set_ylim(-.02,1.02); ax[0].legend(loc='lower right')
ax[0].set_title('Leaky gate cannot hold: period-2 oscillation')
ax[1].plot(pm.mean(0),color='#1f6feb',lw=1.0,label='open fraction of the gate $p$')
ax[1].plot(sm.mean(0),color='#8b949e',lw=1.0,label='slow state $s$')
ax[1].set_xlabel('batch (rule flips every 40)'); ax[1].set_ylabel('value'); ax[1].legend(loc='center right')
for a_ in ax:
    for k in range(0,L,B): a_.axvline(k,color='k',lw=.3,alpha=.18)
fig.tight_layout()
fig.savefig('out/fig2_cycle3.png',dpi=300,bbox_inches='tight',facecolor='white')
fig.savefig('figs_pdf/fig1_2cycle.pdf',bbox_inches='tight',facecolor='white')
print('已生成双面板 Figure 2')
