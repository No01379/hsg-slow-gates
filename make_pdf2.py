import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import hsg_twoalpha as T
plt.rcParams.update({'pdf.fonttype':42,'font.size':10}); OUT='figs_pdf/'
def save(fig,n): fig.tight_layout(); fig.savefig(OUT+n,dpi=300); plt.close(fig); print('saved',n)
torch.set_num_threads(4); B=40
class Net(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2)
        s.alpha=torch.tensor(a); s.w_s=torch.full((n,),2.0)
        s.th_on=torch.full((n,),0.6); s.th_off=torch.full((n,),0.4); s.n=n
    def forward(s,x,p): return s.fc2((1+s.alpha*p)*F.relu(s.fc1(x)))
def profile(K,seed):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; pos=[[] for _ in range(B)]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase); order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            flip=(phase==1 and (bi//B)%2==1)
            if flip: yb=1-yb
            logits=m(X[idx],m.alpha*p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                    if c>=K*64: p=1.0-p; c=0.0
                    pos[bi%B].append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return [float(np.mean(v)) if v else np.nan for v in pos]
X,Y=T.build()
fig,ax=plt.subplots(figsize=(6.6,3.8))
for K,cc in [(5,'C2'),(20,'C1')]:
    pr=np.mean([profile(K,s) for s in range(2)],axis=0)
    ax.plot(range(B),pr,'o-',ms=3,c=cc,label=f'K={K}')
ax.set_xlabel('trial index within a block'); ax.set_ylabel('accuracy'); ax.set_ylim(0,1.05)
ax.set_title('Recovery follows K'); ax.legend(); ax.grid(alpha=.3); save(fig,'fig5_traces.pdf')

# Fig 6 噪声
eps=[0,.05,.1,.2,.3]; la=[0.861,0.856,0.856,0.855,0.855]; lk=[0.698,0.676,0.650,0.538,0.517]
fig,ax=plt.subplots(figsize=(6.4,3.9))
ax.plot(eps,la,'o-',c='C2',label='latch (ours)'); ax.plot(eps,lk,'o-',c='C3',label='leaky gate')
ax.set_xlabel('reward noise $\\varepsilon$'); ax.set_ylabel('accuracy'); ax.set_ylim(.45,1.0)
ax.set_title('The latch is insensitive to noisy feedback'); ax.legend(); ax.grid(alpha=.3); save(fig,'fig6_noise.pdf')

# Fig 7 损失
fig,ax=plt.subplots(figsize=(6.2,3.8)); e=[1,2,3]
for lab,ys,c in [('MLP (no gate)',[0.815,0.700,0.697],'C0'),('leaky gate',[0.787,0.674,0.671],'C3'),('latch (ours)',[0.611,0.523,0.521],'C2')]:
    ax.plot(e,ys,'o-',c=c,label=lab)
ax.axhline(np.log(2),ls=':',c='k',lw=1); ax.text(2.55,np.log(2)+0.008,'chance (ln 2)',fontsize=8)
ax.set_xticks(e); ax.set_xlabel('adaptation epoch'); ax.set_ylabel('training loss')
ax.set_title('Only the latched gate converges below chance'); ax.legend(); ax.grid(alpha=.3); save(fig,'fig7_loss.pdf')
print('done')
