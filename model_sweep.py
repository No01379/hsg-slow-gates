import numpy as np, itertools
exec(open('model_loop3.py').read().split("for tag,sw")[0])
print(f"{'thon':>5} {'thoff':>6} {'精度':>6} {'块间SD':>7} {'门开':>5} {'翻转数':>6}")
best=None
for thon,thoff in [(0.65,0.35),(0.60,0.40),(0.70,0.50),(0.75,0.55),(0.80,0.60)]:
    A,P=sim(switch=True,thon=thon,thoff=thoff,tau=60)
    Aq=A[400:]; Pq=P[400:]
    flips=int(np.sum(np.abs(np.diff(Pq))>0.5))
    blocks=[Aq[i*40:(i+1)*40].mean() for i in range(len(Aq)//40)]
    print(f"{thon:5.2f} {thoff:6.2f} {Aq.mean():6.3f} {np.std(blocks):7.3f} {Pq.mean():5.2f} {flips:6d}")
