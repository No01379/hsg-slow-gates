"""③ 规模检验（手机版）：CIFAR 猫狗，8 epoch 预热 + 2 epoch 切换。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
torch.set_num_threads(4); B=40
d=np.load('data/cifar_catdog.npz')
Xb=torch.from_numpy(d['X'].astype(np.float32)/255.); Yb=torch.from_numpy(d['y'].astype(np.int64))
print('样本',len(Yb),flush=True)
class Net(nn.Module):
    def __init__(s,n=128):
        super().__init__()
        s.c1=nn.Conv2d(3,32,3,padding=1); s.c2=nn.Conv2d(32,64,3,padding=1)
        s.fc1=nn.Linear(64*8*8,n); s.fc2=nn.Linear(n,2); s.n=n; s.a=-2.0
    def forward(s,x,p):
        h=F.max_pool2d(F.relu(s.c1(x)),2); h=F.max_pool2d(F.relu(s.c2(h)),2)
        h=s.fc1(h.flatten(1)); return s.fc2((1.0+s.a*p)*F.relu(h))
def run(mode,seed,K=5):
    torch.manual_seed(seed); m=Net(); opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    p=torch.zeros(m.n); c=0.0; A=[]; g=torch.Generator().manual_seed(seed+1)
    for ep in range(8):
        order=torch.randperm(len(Yb),generator=g)
        for bi in range((len(Yb)-64)//64):
            idx=order[bi*64:(bi+1)*64]
            loss=F.cross_entropy(m(Xb[idx],p),Yb[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): acc0=(m(Xb[:2000],p).argmax(1)==Yb[:2000]).float().mean().item()
    for ep in range(2):
        order=torch.randperm(len(Yb),generator=g)
        for bi in range((len(Yb)-64)//64):
            idx=order[bi*64:(bi+1)*64]; yb=Yb[idx].clone()
            if (bi//B)%2: yb=1-yb
            logits=m(Xb[idx],p); loss=F.cross_entropy(logits,yb)
            with torch.no_grad():
                ok=(logits.argmax(1)==yb).float(); acc=ok.mean().item()
                if mode=='latch':
                    e=int((1-ok).sum()); c=max(0.0,c+e-(64 if e==0 else 0))
                    if c>=K*64: p=1.0-p; c=0.0
                A.append(acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return acc0,float(np.mean(A))
t0=time.time()
for mode in ['none','latch']:
    r=[run(mode,s) for s in range(3)]
    print(f'{mode:6s} 预热后 {np.mean([x[0] for x in r]):.3f} | 切换期 {np.mean([x[1] for x in r]):.3f} | {[round(x[1],3) for x in r]} ({time.time()-t0:.0f}s)',flush=True)
