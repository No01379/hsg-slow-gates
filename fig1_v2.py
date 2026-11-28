import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'font.family':'DejaVu Sans'})

fig,ax=plt.subplots(figsize=(11.5,4.6)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
C={'fast':'#e6eef9','gain':'#fbe3e3','gate':'#fff3d1','state':'#f2f4f7','io':'#eceff3'}
E='#2b2b2b'
def box(x,y,w,h,txt,fc,fs=9.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.12,rounding_size=1.0",fc=fc,ec=E,lw=1.25,zorder=2))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,zorder=3,linespacing=1.4)
def arrow(p1,p2,lw=1.35,ms=12):
    ax.add_patch(FancyArrowPatch(p1,p2,arrowstyle='-|>',mutation_scale=ms,lw=lw,color=E,shrinkA=0.5,shrinkB=1.5,zorder=1))

# 上排
y1,h1=68,16
box(1,  y1,11,h1,'input\n$x_t$',C['io'])
box(15, y1,20,h1,'fast pathway\n$u_t=\\varphi(W_u x_t+b_u)$',C['fast'])
box(38, y1,16,h1,'gain\n$(1+\\alpha p)\\odot u_t$',C['gain'])
box(57, y1,14,h1,'readout\n$W_o h+b_o$',C['io'])
box(74, y1,12,h1,'logits $z_t$',C['io'])
for a,b in [(12,15),(35,38),(54,57),(71,74)]: arrow((a,y1+h1/2),(b,y1+h1/2))

# 门控
box(38,44,16,15,'gate\n$p\\in\\{0,1\\}$',C['gate'])
arrow((46,y1),(46,59))

# 状态：两个变体
y2,h2=20,15
box(15,y2,26,h2,'leaky\n$s_t=(1-\\lambda)s_{t-1}+\\lambda\\sigma(w_s r_t)$',C['state'],9)
box(59,y2,26,h2,'latch\n$c_t\\leftarrow c_t+e_t$, flip at $K$',C['state'],9.2)
arrow((28,y2+h2),(41,44))
arrow((72,y2+h2),(51,44))

# 奖惩总线
ax.plot([6,72],[11,11],color=E,lw=1.35,zorder=1)
arrow((1,11),(6,11))
arrow((28,11),(28,y2))
arrow((72,11),(72,y2))
ax.text(4.0,13.2,'$r_t$',fontsize=10.5,ha='center')

ax.text(50,2.5,'two variants of the same state',ha='center',fontsize=8.5,color='#6b7280',style='italic')
fig.savefig('out/fig_schematic.png',dpi=300,bbox_inches='tight',facecolor='white')
fig.savefig('figs_pdf/fig1_schematic.pdf',bbox_inches='tight',facecolor='white')
print('saved')
