# Impulse response of Adam for a row that gets ONE gradient after a long silence.
# Total displacement in units of lr, per coordinate, vs the closed form
# (1-b1)/sqrt(1-b2) / (1 - b1/sqrt(b2)); and per-occurrence displacement for a row seen every k steps.
import numpy as np
def run(b1,b2,k,steps=6000,eps=1e-10,g=1.0):
    m=v=0.0; x=0.0; t0=steps-2000; disp=[];
    for t in range(1,steps+1):
        gt = g if (t % k == 0) else 0.0
        m=b1*m+(1-b1)*gt; v=b2*v+(1-b2)*gt*gt
        mh=m/(1-b1**t); vh=v/(1-b2**t)
        x-= mh/(np.sqrt(vh)+eps)
        if t==t0: x0=x
    n_occ = sum(1 for t in range(t0+1,steps+1) if t%k==0)
    return (x0-x)/n_occ
def closed(b1,b2): return (1-b1)/np.sqrt(1-b2)/(1-b1/np.sqrt(b2))
for b1,b2,name in [(0.8,0.995,'nanochat wte'),(0.8,0.96,'nanochat lm_head'),(0.9,0.95,'common LLM'),(0.9,0.999,'PyTorch default')]:
    print(f"{name:16s} b=({b1},{b2}) closed-form cap {closed(b1,b2):6.2f} lr")
    for k in [1,2,4,16,64,256,1000]:
        d=run(b1,b2,k,steps=max(6000,3*k+2000))
        print(f"   seen every {k:5d} steps: displacement/occurrence {d:7.2f} lr   sqrt(k)={np.sqrt(k):6.2f}")
