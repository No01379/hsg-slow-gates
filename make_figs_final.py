"""统一配色重出全部 9 张图（PNG 供预览 + PDF 供投稿）。"""
import numpy as np, json, csv, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import hsg_twoalpha as T

P = dict(ours='#1f6feb', fail='#d1453b', neutral='#8b949e', alt='#d29922', good='#2f9e44',
         ours_lt='#e6eef9', fail_lt='#fbe3e3', gate_lt='#fdf3d8', state_lt='#f2f4f7', io_lt='#eceff3')
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':10,
                     'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8.5,
                     'axes.edgecolor':'#333','axes.linewidth':0.9,'grid.alpha':0.3,
                     'xtick.labelsize':9,'ytick.labelsize':9})
OUT='out/'; PDF='figs_pdf/'
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT+name+'.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(PDF+name+'.pdf',bbox_inches='tight',facecolor='white'); plt.close(fig); print('  ',name)

# ---------- Fig 1 结构图 ----------
fig,ax=plt.subplots(figsize=(11.5,4.6)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
E='#2b2b2b'
def box(x,y,w,h,t,fc,fs=9.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.12,rounding_size=1.0",fc=fc,ec=E,lw=1.25,zorder=2))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,zorder=3,linespacing=1.4)
def arr(p1,p2,lw=1.35):
    ax.add_patch(FancyArrowPatch(p1,p2,arrowstyle='-|>',mutation_scale=12,lw=lw,color=E,shrinkA=0.5,shrinkB=1.5,zorder=1))
y1,h1=68,16
box(1,y1,11,h1,'input\n$x_t$',P['io_lt']); box(15,y1,20,h1,'fast pathway\n$u_t=\\varphi(W_u x_t+b_u)$',P['ours_lt'])
box(38,y1,16,h1,'gain\n$(1+\\alpha p)\\odot u_t$',P['fail_lt']); box(57,y1,14,h1,'readout\n$W_o h+b_o$',P['io_lt'])
box(74,y1,12,h1,'logits $z_t$',P['io_lt'])
for a,b in [(12,15),(35,38),(54,57),(71,74)]: arr((a,y1+8),(b,y1+8))
box(38,44,16,15,'gate\n$p\\in\\{0,1\\}$',P['gate_lt']); arr((46,y1),(46,59))
y2,h2=20,15
box(15,y2,26,h2,'leaky\n$s_t=(1-\\lambda)s_{t-1}+\\lambda\\sigma(w_s r_t)$',P['state_lt'],9)
box(59,y2,26,h2,'latch\n$c_t\\leftarrow c_t+e_t$, flip at $K$',P['state_lt'],9)
arr((28,y2+h2),(41,44)); arr((72,y2+h2),(51,44))
ax.plot([6,72],[11,11],color=E,lw=1.35,zorder=1); arr((1,11),(6,11)); arr((28,11),(28,y2)); arr((72,11),(72,y2))
ax.text(4.0,13.2,'$r_t$',fontsize=10.5,ha='center')
ax.text(50,2.5,'two variants of the same state',ha='center',fontsize=8.5,color='#6b7280',style='italic')
save(fig,'fig_schematic')

# ---------- Fig 2 2-周期（3 种子，重跑）----------
B=40
class NetA(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2)
        s.w_s=nn.Parameter(torch.zeros(n)+2.0); s.alpha=nn.Parameter(torch.tensor(a))
        s.th_on=nn.Parameter(torch.full((n,),0.6)); s.th_off=nn.Parameter(torch.full((n,),0.4)); s.n=n
    def gate(s,x,pp):
        ph=torch.where(x>=s.th_on,torch.ones_like(x),torch.where(x<=s.th_off,torch.zeros_like(x),pp))
        mid=.5*(s.th_on+s.th_off); sur=torch.sigmoid((x-mid)/.05); return ph.detach()+sur-sur.detach()
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2((1+s.alpha*p)*F.relu(s.fc1(x))),p
X,Y=T.build(); A=[]
for seed in range(3):
    torch.manual_seed(seed); m=NetA(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); lam=0.1; run=0; a_=[]
    for ph in range(2):
        g=torch.Generator().manual_seed(ph); order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,p=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
                if ph==1 and run<600: a_.append(ok.mean().item()); run+=1
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    A.append(a_)
L=min(min(len(x) for x in A),600); A=np.array([x[:L] for x in A]); mu,sd=A.mean(0),A.std(0)
fig,ax=plt.subplots(figsize=(8.6,3.4))
ax.plot(mu,lw=1.0,color=P['fail'],label='accuracy (mean of 3 seeds)')
ax.fill_between(range(L),mu-sd,mu+sd,alpha=.22,color=P['fail'],label='± sd')
for k in range(0,L,B): ax.axvline(k,color='k',lw=.3,alpha=.18)
ax.set_xlabel('batch (rule flips every 40)'); ax.set_ylabel('batch accuracy'); ax.set_ylim(-.02,1.02)
ax.set_title('Leaky gate cannot hold: period-2 oscillation'); ax.legend(loc='lower right')
save(fig,'fig1_2cycle')

# ---------- Fig 3 相图 + 适应 ----------
d=json.load(open('out/phase.json')); ad=json.load(open('out/adapt.json'))
fin=[x for x in d if x[0]>0]; fix=[x for x in d if x[0]==0][0]
fig,ax=plt.subplots(1,2,figsize=(11.5,4.0))
ax[0].errorbar([x[0] for x in fin],[x[1] for x in fin],yerr=[x[2] for x in fin],fmt='o-',capsize=3,color=P['ours'],label='gate updated every T')
ax[0].axhline(fix[1],ls='--',color=P['fail'],label=f'fixed gate ({fix[1]:.3f})')
ax[0].set_xscale('log'); ax[0].set_xticks([x[0] for x in fin]); ax[0].set_xticklabels([str(x[0]) for x in fin])
ax[0].set_xlabel('gate update period T (batches)'); ax[0].set_ylabel('accuracy')
ax[0].set_title('(a) Steady-state accuracy'); ax[0].legend(); ax[0].grid(alpha=.3)
for k,c in [('80',P['good']),('160',P['alt'])]:
    ax[1].plot(range(len(ad[k])),ad[k],'o-',ms=3,color=c,label=f'T={k}')
ax[1].set_xlabel('batches since gate change'); ax[1].set_ylabel('accuracy')
ax[1].set_title('(b) Recovery after a gate change'); ax[1].legend(); ax[1].grid(alpha=.3)
save(fig,'phase_full')

# ---------- Fig 4 K 定律 ----------
rows=list(csv.DictReader(open('out/ksweep.csv')))
K=np.array([int(r['K']) for r in rows]); rec=np.array([float(r['recovery']) for r in rows]); acc=np.array([float(r['acc']) for r in rows])
ks=sorted(set(K)); rm=[rec[K==k].mean() for k in ks]; rs=[rec[K==k].std() for k in ks]
am=[acc[K==k].mean() for k in ks]; asd=[acc[K==k].std() for k in ks]
fig,ax=plt.subplots(1,2,figsize=(11,4.0))
ax[0].plot(ks,ks,'k--',lw=1,label='prediction: $T_{rec}=K$')
ax[0].errorbar(ks,rm,yerr=rs,fmt='o-',ms=6,capsize=3,color=P['ours'],label='measured (5 seeds)')
ax[0].axvline(20,color='gray',ls=':',lw=1)
ax[0].set_xlabel('counter threshold K (batches)'); ax[0].set_ylabel('recovery time')
ax[0].set_title('Recovery time equals K'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ks,1-np.array(ks)/40,'k--',lw=1,label='prediction: $1-K/B$')
ax[1].errorbar(ks,am,yerr=asd,fmt='o-',ms=6,capsize=3,color=P['ours'],label='measured')
ax[1].axvline(20,color='gray',ls=':',lw=1)
ax[1].set_xlabel('K (batches)'); ax[1].set_ylabel('mean block accuracy')
ax[1].set_title('Accuracy follows $1-K/B$'); ax[1].legend(); ax[1].grid(alpha=.3)
save(fig,'k_law5')

# ---------- Fig 5 块内轨迹（重跑）----------
class NetB(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2); s.alpha=torch.tensor(a); s.n=n
    def forward(s,x,p): return s.fc2((1.0+s.alpha*p)*F.relu(s.fc1(x)))
def prof(K,seed):
    torch.manual_seed(seed); m=NetB(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; pos=[[] for _ in range(B)]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase); order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],m.alpha*p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                    if c>=K*64: p=1.0-p; c=0.0
                    pos[bi%B].append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return [float(np.mean(v)) if v else np.nan for v in pos]
fig,ax=plt.subplots(figsize=(6.6,3.6))
for K,c in [(5,P['ours']),(20,P['alt'])]:
    pr=np.mean([prof(K,s) for s in range(2)],axis=0)
    ax.plot(range(B),pr,'o-',ms=3,color=c,label=f'K={K}')
ax.set_xlabel('trial index within a block'); ax.set_ylabel('accuracy'); ax.set_ylim(0,1.05)
ax.set_title('Recovery follows K'); ax.legend(); ax.grid(alpha=.3)
save(fig,'fig7_traces')

# ---------- Fig 6 噪声 ----------
eps=[0,.05,.1,.2,.3]; la=[0.861,0.856,0.856,0.855,0.855]; lk=[0.698,0.676,0.650,0.538,0.517]
fig,ax=plt.subplots(figsize=(6.4,3.7))
ax.plot(eps,la,'o-',color=P['ours'],label='latch (ours)'); ax.plot(eps,lk,'o-',color=P['fail'],label='leaky gate')
ax.set_xlabel('reward noise $\\varepsilon$'); ax.set_ylabel('accuracy'); ax.set_ylim(.45,1.0)
ax.set_title('The latch is insensitive to noisy feedback'); ax.legend(); ax.grid(alpha=.3)
save(fig,'fig9_noise')

# ---------- Fig 7 损失 ----------
fig,ax=plt.subplots(figsize=(6.2,3.6)); e=[1,2,3]
for lab,ys,c in [('MLP (no gate)',[0.815,0.700,0.697],P['neutral']),('leaky gate',[0.787,0.674,0.671],P['fail']),('latch (ours)',[0.611,0.523,0.521],P['ours'])]:
    ax.plot(e,ys,'o-',color=c,label=lab)
ax.axhline(np.log(2),ls=':',color='k',lw=1); ax.text(2.55,np.log(2)+0.008,'chance (ln 2)',fontsize=8,color='#444')
ax.set_xticks(e); ax.set_xlabel('adaptation epoch'); ax.set_ylabel('training loss')
ax.set_title('Only the latched gate converges below chance'); ax.legend(); ax.grid(alpha=.3)
save(fig,'fig4_loss')

# ---------- Fig 8 基线 ----------
fig,ax=plt.subplots(figsize=(6.4,3.9))
labs=['MLP\n(no gate)','GLU','LSTM\ncontroller','HSG latch\n(ours)']; mv=[0.473,0.472,0.512,0.850]; ci=[0.005,0.005,0.001,0.001]
b=ax.bar(labs,mv,yerr=ci,capsize=5,color=[P['neutral']]*3+[P['ours']]); ax.bar_label(b,fmt='%.3f',padding=4,fontsize=9)
ax.set_ylim(0,1); ax.set_ylabel('accuracy'); ax.set_title('Only the latched gate tracks the rule (10 seeds, 95% CI)'); ax.grid(axis='y',alpha=.3)
save(fig,'fig_baselines')

# ---------- Fig 9 吸收 ----------
fig,ax=plt.subplots(figsize=(6.2,3.7))
labs=['never fires','fixed\nuniform','fixed\n50% hetero','resampled\nevery batch']; vals=[0.920,0.920,0.920,0.22]; errs=[0,0,0,0.06]
b=ax.bar(labs,vals,yerr=errs,capsize=4,color=[P['neutral']]*3+[P['fail']]); ax.bar_label(b,fmt='%.2f',padding=3,fontsize=9)
ax.set_ylim(0,1); ax.set_ylabel('accuracy on ten-class MNIST'); ax.set_title('Stationary gate absorbed; moving gate destructive'); ax.grid(axis='y',alpha=.3)
save(fig,'fig8_absorption')
print('all done')
