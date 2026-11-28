"""骨干网络实验：卷积 / 自注意力 取代 MLP 特征层，检验门控是否仍然有效。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
import hsg_twoalpha as T
torch.set_num_threads(4); B=40

class CNN(nn.Module):
    def __init__(s,n=64):
        super().__init__(); s.c1=nn.Conv2d(1,16,3,padding=1); s.c2=nn.Conv2d(16,32,3,padding=1)
        s.fc=nn.Linear(32*2*2,n); s.out=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p):
        h=x.view(-1,1,8,8); h=F.max_pool2d(F.relu(s.c1(h)),2); h=F.max_pool2d(F.relu(s.c2(h)),2)
        h=(1.0+s.alpha*p)*F.relu(s.fc(h.flatten(1)))
        return s.out(h)

class Attn(nn.Module):
    def __init__(s,n=64,d=32,heads=4):
        super().__init__(); s.emb=nn.Linear(8,d)
        s.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        s.ffn=nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,d))
        s.n1=nn.LayerNorm(d); s.n2=nn.LayerNorm(d)
        s.fc=nn.Linear(d,n); s.out=nn.Linear(n,2); s.n=n; s.alpha=-2.0
    def forward(s,x,p):
        t=s.emb(x.view(-1,8,8)); a,_=s.attn(t,t,t); t=s.n1(t+a); t=s.n2(t+s.ffn(t))
        h=(1.0+s.alpha*p)*F.relu(s.fc(t.mean(1)))
        return s.out(h)

def run(X,Y,arch,mode,seed,K=5):
    torch.manual_seed(seed); m=CNN() if arch=='cnn' else Attn()
    opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]
    for phase in range(2):
        g=torch.Generator().manual_seed(seed*10+phase); order=torch.randperm(len(X),generator=g)
        for bi in range((len(X)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Y[idx]
            if phase==1 and (bi//B)%2: yb=1-yb
            logits=m(X[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if phase==1:
                    if mode=='latch':
                        e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                        if c>=K*64: p=1.0-p; c=0.0
                    A.append(acc)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return float(np.mean(A))

if __name__=='__main__':
    t0=time.time(); X,Y=T.build()
    print("== 卷积骨干（digits 3v8, 3 种子）")
    for mode in ['none','latch']:
        v=[run(X,Y,'cnn',mode,s) for s in range(3)]
        print(f"  {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
    print("== 注意力骨干（digits 3v8, 3 种子）")
    for mode in ['none','latch']:
        v=[run(X,Y,'attn',mode,s) for s in range(3)]
        print(f"  {mode:6s} {np.mean(v):.3f}  {[round(x,3) for x in v]}")
    print(f"总耗时 {time.time()-t0:.0f}s")
