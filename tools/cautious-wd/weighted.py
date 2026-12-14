# Weighted mask fraction sum(w^2 m)/sum(w^2): the share of squared weight that cautious WD actually decays.
import numpy as np
def orth(G):
    U,_,Vt=np.linalg.svd(G,full_matrices=False); return U@Vt
for beta in [0.0,0.95]:
    rng=np.random.default_rng(0); m=n=128; lr,wd=0.02,0.28
    W=rng.standard_normal((m,n))*0.02; M=np.zeros((m,n)); fw=[];fm=[]
    for t in range(3000):
        G=rng.standard_normal((m,n)); M=beta*M+G; u=orth(beta*M+G)
        mask=(u*W>=0)
        if t>1500: fw.append((W*W*mask).sum()/(W*W).sum()); fm.append(mask.mean())
        W=W-lr*(u+wd*W*mask)
    print(f"beta={beta}: mask fraction {np.mean(fm):.3f}, squared-weight-weighted fraction {np.mean(fw):.3f}, predicted norm ratio vs plain 1/sqrt(weighted)={1/np.sqrt(np.mean(fw)):.3f}")
