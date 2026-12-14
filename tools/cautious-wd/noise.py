# Experiment A: pure-noise updates. Equilibrium weight norm and angular update
# under Muon-style (orthogonalised) updates with plain vs cautious weight decay.
import numpy as np, sys
def orth(G):
    U,_,Vt = np.linalg.svd(G, full_matrices=False); return U@Vt
def run(m,n,lr,wd,cautious,beta=0.0,steps=None,seed=0):
    rng=np.random.default_rng(seed)
    W=rng.standard_normal((m,n))*0.02; M=np.zeros((m,n))
    steps=steps or int(8/(lr*wd))
    norms=[];angs=[];masks=[]
    for t in range(steps):
        G=rng.standard_normal((m,n))
        M=beta*M+G if beta else G
        u=orth(beta*M+G if beta else G)*np.sqrt(max(1,m/n))  # nesterov-ish
        mask=(u*W>=0) if cautious else np.ones_like(W)
        Wn=W-lr*(u+wd*W*mask)
        if t>steps*0.6:
            norms.append(np.linalg.norm(Wn)); masks.append(mask.mean())
            c=np.sum(W*Wn)/np.linalg.norm(W)/np.linalg.norm(Wn); angs.append(np.arccos(min(1,c)))
        W=Wn
    return np.mean(norms),np.mean(angs),np.mean(masks)
m,n=64,32
U2=min(m,n)*max(1,m/n)   # ||u||_F^2
print("m,n=",m,n,"||u||_F^2=",U2)
for beta in [0.0,0.95]:
  for lr,wd in [(0.02,0.1),(0.02,0.3),(0.005,0.2)]:
    pl=run(m,n,lr,wd,False,beta); ca=run(m,n,lr,wd,True,beta)
    pred_pl=np.sqrt(lr*U2/(2*wd)); pred_ca=np.sqrt(lr*U2/wd)
    print(f"beta={beta} lr={lr} wd={wd}: plain norm {pl[0]:.3f} (pred {pred_pl:.3f}) ang {pl[1]:.4f} (pred {np.sqrt(2*lr*wd):.4f}) | cautious norm {ca[0]:.3f} (pred {pred_ca:.3f}) ang {ca[1]:.4f} (pred {np.sqrt(lr*wd):.4f}) mask {ca[2]:.3f} | norm ratio {ca[0]/pl[0]:.3f}")
