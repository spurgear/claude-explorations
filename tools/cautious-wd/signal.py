# Experiment B: a learning task. Teacher softmax classifier; student is either
# scale-invariant (row-normalised W, like QK-norm) or a plain linear layer.
# Muon-style update (Nesterov momentum 0.95, exact polar factor), LR constant then
# linear warmdown over the last half. Sweep weight decay for plain vs cautious.
import numpy as np, sys, itertools
K,n,S,B=32,64,3.0,32
def orth(G):
    U,_,Vt=np.linalg.svd(G,full_matrices=False); return U@Vt
def setup(seed):
    r=np.random.default_rng(1000+seed)
    Ws=r.standard_normal((K,n)); Ws/=np.linalg.norm(Ws,axis=1,keepdims=True)
    Xte=r.standard_normal((20000,n)); Pte=softmax(S*Xte@Ws.T)
    return Ws,Xte,Pte
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def logits(W,X,inv):
    if inv: return S*X@(W/np.linalg.norm(W,axis=1,keepdims=True)).T
    return X@W.T
def run(lr,wd,cautious,inv,steps=3000,seed=0,wd_sched="const"):
    Ws,Xte,Pte=setup(seed); r=np.random.default_rng(seed)
    W=r.standard_normal((K,n))*(1.0 if inv else 0.01); M=np.zeros_like(W)
    fr=[];
    for t in range(steps):
        X=r.standard_normal((B,n)); P=softmax(S*X@Ws.T)
        y=(P.cumsum(1)>r.random((B,1))).argmax(1); Y=np.eye(K)[y]
        p=softmax(logits(W,X,inv)); G=(p-Y).T@X/B
        if inv:
            nr=np.linalg.norm(W,axis=1,keepdims=True); Wh=W/nr; G=S*G
            G=(G-(G*Wh).sum(1,keepdims=True)*Wh)/nr
        M=0.95*M+G; u=orth(0.95*M+G)*np.sqrt(max(1,K/n))
        f=min(1.0,2*(1-t/steps)); l=lr*f
        lam=wd*(0.5*(1+np.cos(np.pi*t/steps)) if wd_sched=="cos" else 1.0)
        mask=(u*W>=0) if cautious else 1.0
        if cautious and t%50==0: fr.append(mask.mean())
        W=W-l*(u+lam*W*mask)
    q=softmax(logits(W,Xte,inv))
    kl=np.mean(np.sum(Pte*(np.log(Pte+1e-12)-np.log(q+1e-12)),1))
    return kl, np.linalg.norm(W), (np.mean(fr) if fr else 1.0)
if __name__=="__main__":
    inv=sys.argv[1]=="inv"; sched=sys.argv[2] if len(sys.argv)>2 else "const"
    lrs=[float(a) for a in sys.argv[3].split(",")] if len(sys.argv)>3 else [0.02]
    wds=[0,0.05,0.1,0.2,0.4,0.8,1.6,3.2]
    for lr in lrs:
      for c in [False,True]:
        for wd in wds:
          res=[run(lr,wd,c,inv,seed=s,wd_sched=sched) for s in range(3)]
          kl=np.mean([x[0] for x in res]); nm=np.mean([x[1] for x in res]); fr=np.mean([x[2] for x in res])
          print(f"{'inv' if inv else 'lin'} {sched} lr={lr} {'cautious' if c else 'plain   '} wd={wd:<4} KL={kl:.4f} norm={nm:.2f} maskfrac={fr:.2f}",flush=True)
