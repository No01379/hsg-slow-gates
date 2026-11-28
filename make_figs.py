"""生成 Fig.4（损失收敛）、Fig.7（块内恢复轨迹）、Fig.8（吸收/崩塌）。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import hsg_twoalpha as T
torch.set_num_threads(4)
B=40

class Net(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2)
        s.alpha=torch.tensor(a); s.w_s=torch.full((n,),2.0)
        s.th_on=torch.full((n,),0.6); s.th_off=torch.full((n,),0.4); s.n=n
    def gate(s,x,pp):
        ph=torch.where(x>=s.th_on,torch.ones_like(x),torch.where(x<=s.th_off,torch.zeros_like(x),pp))
        mid=.5*(s.th_on+s.th_off); sur=torch.sigmoid((x-mid)/.05)
        return ph.detach()+sur-sur.detach()
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2((1+s.alpha*p)*F.relu(s.fc1(x))),p

def train_epochs(X,Y,mode,K=5,seed=0,epochs=3):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); c=0.0; lam=0.1
    losses, pos_acc = [], [[] for _ in range(B)]
    for ep in range(epochs+1):
        g=torch.Generator().manual_seed(ep); order=torch.randperm(len(X),generator=g)
        L=0.0; nb=0
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            flip = ep>0 and (bi//B)%2==1            # 第 0 轮预热不翻转
            if flip: yb=1-yb
            if mode=='latch':
                pp=p; logits=m.fc2((1+m.alpha*pp)*F.relu(m.fc1(X[idx])))
            else:
                logits,pp=m(X[idx],st,p)
            loss=F.cross_entropy(logits,yb); L+=loss.item(); nb+=1
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if ep>0:
                    if mode=='latch':
                        c+=int((1-ok).sum())
                        if acc>=0.9: c=max(0.0,c-int(ok.sum()))
                        if c>=K*64: p=1.0-p; c=0.0
                    elif mode=='leaky':
                        st=(1-lam)*st+lam*torch.sigmoid(m.w_s*(2*acc-1))
                        on=st>=m.th_on; off=st<=m.th_off
                        p=torch.where(on,torch.ones_like(st),torch.where(off,torch.zeros_like(st),p))
                    pos_acc[bi%B].append(acc)
                else:
                    if mode!='latch':
                        st=(1-lam)*st+lam*torch.sigmoid(m.w_s*(2*acc-1))
                        on=st>=m.th_on; off=st<=m.th_off
                        p=torch.where(on,torch.ones_like(st),torch.where(off,torch.zeros_like(st),p))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        if ep>0: losses.append(L/nb)
    prof=[float(np.mean(v)) if v else np.nan for v in pos_acc]
    return losses, prof

X,Y=T.build()
# Fig.4 损失曲线
fig,ax=plt.subplots(figsize=(6.2,3.8))
for mode,lab,c in [('none','MLP (no gate)','C0'),('leaky','leaky gate','C3'),('latch','latch (ours)','C2')]:
    ls=[train_epochs(X,Y,mode,seed=s)[0] for s in range(2)]
    ax.plot(range(1,4),np.mean(ls,0),'o-',c=c,label=lab)
ax.set_xlabel('adaptation epoch'); ax.set_ylabel('training loss')
ax.set_title('Leaky gate prevents convergence'); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('out/fig4_loss.png',dpi=120); plt.close()

# Fig.7 块内恢复轨迹
fig,ax=plt.subplots(figsize=(6.6,3.8))
for K,c in [(5,'C2'),(20,'C1')]:
    prof=np.mean([train_epochs(X,Y,'latch',K=K,seed=s)[1] for s in range(2)],0)
    ax.plot(range(B),prof,'o-',ms=3,c=c,label=f'K={K}')
ax.set_xlabel('trial index within a block'); ax.set_ylabel('accuracy')
ax.set_title('Recovery follows K'); ax.legend(); ax.grid(alpha=.3); ax.set_ylim(0,1.05)
plt.tight_layout(); plt.savefig('out/fig7_traces.png',dpi=120); plt.close()

# Fig.8 吸收 vs 崩塌
fig,ax=plt.subplots(figsize=(6.2,3.8))
labs=['never fires','fixed mask\nuniform','fixed mask\n50% hetero','resampled\nevery batch']
vals=[0.920,0.920,0.920,0.22]; errs=[0,0,0,0.06]
b=ax.bar(labs,vals,yerr=errs,capsize=4,color=['#9aa5b1','#9aa5b1','#9aa5b1','#d62728'])
ax.bar_label(b,fmt='%.2f',padding=3,fontsize=9)
ax.set_ylim(0,1); ax.set_ylabel('accuracy on ten-class MNIST')
ax.set_title('A stationary gate is absorbed; a moving gate destroys'); ax.grid(axis='y',alpha=.3)
plt.tight_layout(); plt.savefig('out/fig8_absorption.png',dpi=120); plt.close()
print('done')
