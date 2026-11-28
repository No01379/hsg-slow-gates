"""把 9 张图重出为矢量 PDF（投稿用），PNG 保留供预览。"""
import numpy as np, json, csv, torch, torch.nn as nn, torch.nn.functional as F, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import hsg_twoalpha as T
OUT='figs_pdf/'
plt.rcParams.update({'pdf.fonttype':42,'font.size':10})
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT+name,dpi=300); plt.close(fig); print('saved',name)

# ---- Fig 1 结构图 ----
fig,ax=plt.subplots(figsize=(9.4,4.2)); ax.axis('off')
def box(x,y,w,h,t,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.015",fc=fc,ec='#333',lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,lw=1.1,color='#333'))
box(.01,.72,.12,.2,'input\n$x_t$','#eef3f8'); box(.17,.72,.2,.2,'fast pathway\n$u=\\phi(W_u x+b)$','#e8f1fb')
box(.41,.72,.16,.2,'gain\n$(1+\\alpha p)\\odot u$','#fdeaea'); box(.61,.72,.14,.2,'readout\n$W_o h+b_o$','#eef3f8')
box(.79,.72,.14,.2,'logits $z_t$','#eef3f8')
for a,b in [(.13,.17),(.37,.41),(.57,.61),(.75,.79)]: arr(a,.82,b,.82)
box(.41,.42,.16,.18,'gate $p\\in\\{0,1\\}$','#fff6e0'); arr(.49,.72,.49,.60)
box(.06,.08,.34,.20,'leaky state  $s_t=(1-\\lambda)s+\\lambda\\sigma(w_s r_t)$','#f5f5f5')
box(.58,.08,.36,.20,'latch counter  $c_t$, flip at $K$, reset','#f5f5f5')
arr(.23,.28,.45,.42); arr(.76,.28,.53,.42)
ax.text(.5,.01,'$r_t$: scalar trial reward',ha='center',fontsize=8,color='#555')
ax.text(.5,.30,'two variants of the same state',ha='center',fontsize=8,color='#777',style='italic')
ax.set_xlim(0,1); ax.set_ylim(0,1); save(fig,'fig1_schematic.pdf')

# ---- Fig 2 2-周期（3 种子，重跑）----
B=40
class Net(nn.Module):
    def __init__(s,n=64,a=-2.0):
        super().__init__(); s.fc1=nn.Linear(64,n); s.fc2=nn.Linear(n,2)
        s.w_s=nn.Parameter(torch.zeros(n)+2.0); s.alpha=nn.Parameter(torch.tensor(a))
        s.th_on=nn.Parameter(torch.full((n,),0.6)); s.th_off=nn.Parameter(torch.full((n,),0.4)); s.n=n
    def gate(s,x,pp):
        ph=torch.where(x>=s.th_on,torch.ones_like(x),torch.where(x<=s.th_off,torch.zeros_like(x),pp))
        mid=.5*(s.th_on+s.th_off); sur=torch.sigmoid((x-mid)/.05)
        return ph.detach()+sur-sur.detach()
    def forward(s,x,st,pp):
        p=s.gate(st,pp); return s.fc2((1+s.alpha*p)*F.relu(s.fc1(x))),p
X,Y=T.build(); A,P,S=[],[],[]
for seed in range(3):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    st=torch.full((m.n,),0.5); p=torch.zeros(m.n); lam=0.1; run=0; a_,p_,s_=[],[],[]
    for ph in range(2):
        g=torch.Generator().manual_seed(ph); order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if ph==1 and (bi//B)%2: yb=1-yb
            logits,p=m(X[idx],st,p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float()
                for rv in (ok*2-1): st=(1-lam)*st+lam*torch.sigmoid(m.w_s*rv)
                if ph==1 and run<600:
                    a_.append(ok.mean().item()); p_.append(float(p.mean())); s_.append(float(st.mean())); run+=1
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    A.append(a_);P.append(p_);S.append(s_)
L=min(min(len(x) for x in A),600)
A=np.array([x[:L] for x in A]);P=np.array([x[:L] for x in P]);S=np.array([x[:L] for x in S])
fig,ax=plt.subplots(2,1,figsize=(9,5.6),sharex=True)
ax[0].plot(A.mean(0),lw=1.0,label='accuracy (mean of 3 seeds)'); ax[0].fill_between(range(L),A.mean(0)-A.std(0),A.mean(0)+A.std(0),alpha=.25)
ax[0].set_ylabel('batch accuracy'); ax[0].set_ylim(-.02,1.02); ax[0].legend(fontsize=8,loc='lower right')
ax[0].set_title('Leaky gate cannot hold: period-2 oscillation')
for k in range(0,L,B): ax[0].axvline(k,color='k',lw=.3,alpha=.22)
ax[1].step(range(L),P.mean(0),lw=1.2,label='gate state p (mean)'); ax[1].plot(S.mean(0),lw=1,ls='--',label='slow state s (mean)')
ax[1].set_ylabel('gate / slow state'); ax[1].set_xlabel('batch (rule flips every 40)')
ax[1].legend(fontsize=8); 
for k in range(0,L,B): ax[1].axvline(k,color='k',lw=.3,alpha=.22)
save(fig,'fig2_cycle3.pdf')

# ---- Fig 3 相图 + 适应曲线 ----
d=json.load(open('out/phase.json')); ad=json.load(open('out/adapt.json'))
fin=[x for x in d if x[0]>0]; fix=[x for x in d if x[0]==0][0]
fig,ax=plt.subplots(1,2,figsize=(11.5,4.2))
ax[0].errorbar([x[0] for x in fin],[x[1] for x in fin],yerr=[x[2] for x in fin],fmt='o-',capsize=3)
ax[0].axhline(fix[1],ls='--',label=f'fixed mask ({fix[1]:.3f})')
ax[0].set_xscale('log'); ax[0].set_xticks([x[0] for x in fin]); ax[0].set_xticklabels([str(x[0]) for x in fin])
ax[0].set_xlabel('gate update period T (batches)'); ax[0].set_ylabel('accuracy'); ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)
ax[0].set_title('(a) Steady-state accuracy vs update period')
for k,c in [('80','C2'),('160','C1')]:
    ax[1].plot(range(len(ad[k])),ad[k],'o-',ms=3,c=c,label=f'T={k}')
ax[1].set_xlabel('batches since gate change'); ax[1].set_ylabel('accuracy'); ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)
ax[1].set_title('(b) Recovery after a gate change')
save(fig,'fig3_phase.pdf')

# ---- Fig 4 K 定律 ----
rows=list(csv.DictReader(open('out/ksweep.csv')))
K=np.array([int(r['K']) for r in rows]); rec=np.array([float(r['recovery']) for r in rows]); acc=np.array([float(r['acc']) for r in rows])
ks=sorted(set(K)); rm=[rec[K==k].mean() for k in ks]; rs=[rec[K==k].std() for k in ks]
am=[acc[K==k].mean() for k in ks]; asd=[acc[K==k].std() for k in ks]
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].plot(ks,ks,'k--',lw=1,label='prediction: $T_{rec}=K$'); ax[0].errorbar(ks,rm,yerr=rs,fmt='o-',ms=6,capsize=3,label='measured (5 seeds)')
ax[0].axvline(20,color='gray',ls=':',lw=1); ax[0].set_xlabel('counter threshold K (batches)'); ax[0].set_ylabel('recovery time'); ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)
ax[0].set_title('Recovery time equals K')
ax[1].plot(ks,1-np.array(ks)/40,'k--',lw=1,label='prediction: $1-K/B$'); ax[1].errorbar(ks,am,yerr=asd,fmt='o-',ms=6,capsize=3,label='measured')
ax[1].axvline(20,color='gray',ls=':',lw=1); ax[1].set_xlabel('K (batches)'); ax[1].set_ylabel('mean block accuracy'); ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)
ax[1].set_title('Accuracy follows $1-K/B$')
save(fig,'fig4_klaw.pdf')

# ---- Fig 8 基线柱状 ----
fig,ax=plt.subplots(figsize=(6.4,4.0))
labs=['MLP\n(no gate)','GLU','LSTM\ncontroller','HSG latch\n(ours)']; m=[0.473,0.472,0.512,0.850]; ci=[0.005,0.005,0.001,0.001]
b=ax.bar(labs,m,yerr=ci,capsize=5,color=['#9aa5b1','#9aa5b1','#9aa5b1','#1f77b4']); ax.bar_label(b,fmt='%.3f',padding=4,fontsize=9)
ax.set_ylim(0,1); ax.set_ylabel('accuracy'); ax.set_title('Only the latched gate tracks the rule (10 seeds, 95% CI)'); ax.grid(axis='y',alpha=.3)
save(fig,'fig8_baselines.pdf')

# ---- Fig 9 吸收 ----
fig,ax=plt.subplots(figsize=(6.2,3.8))
labs=['never fires','fixed mask\nuniform','fixed mask\n50% hetero','resampled\nevery batch']; vals=[0.920,0.920,0.920,0.22]; errs=[0,0,0,0.06]
b=ax.bar(labs,vals,yerr=errs,capsize=4,color=['#9aa5b1','#9aa5b1','#9aa5b1','#d62728']); ax.bar_label(b,fmt='%.2f',padding=3,fontsize=9)
ax.set_ylim(0,1); ax.set_ylabel('accuracy on ten-class MNIST'); ax.set_title('Stationary gate absorbed; moving gate destructive'); ax.grid(axis='y',alpha=.3)
save(fig,'fig9_absorption.pdf')
print('core figures done')
