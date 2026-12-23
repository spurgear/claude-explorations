"""Same label budget N, two ways to spend it: all on random answers, or half on random answers and half on
comparisons between best-of-k winners of a first proxy (k log-uniform in 1..1000).  hump gold, width 64."""
import sys,json,numpy as np,jax,jax.numpy as jnp
import bon as B, hump
out=open(sys.argv[1],'a')
for a in sys.argv[2:]:
    N,seed=map(int,a.split(',')); g=hump.gold('hump',seed)
    M=N+max(200,N//5); rng=np.random.default_rng(seed)
    lab=lambda X:(rng.uniform(size=len(X))<1/(1+np.exp(-2*np.asarray(g(X[:,0])-g(X[:,1]))))).astype(np.float32)
    # strictly equal budget: M pairs, each labelled once.  Even rows are random pairs and are all p1 ever sees;
    # odd rows are pairs of p1's winners.  p2 trains on the same even rows (same labels) plus the odd ones.
    X=rng.normal(size=(M,2,B.D)).astype(np.float32); even=np.arange(M)%2==0; y=np.zeros(M,np.float32); y[even]=lab(X[even])
    p1,_,_=B.train(g,int(even[:N].sum()),64,seed,steps=2000,data=(jnp.array(X[even]),jnp.array(y[even])))
    x=jax.random.normal(jax.random.PRNGKey(777+seed),(1_000_000,B.D)); s=np.asarray(jax.jit(p1)(x)); o=np.argsort(s)
    k=np.exp(rng.uniform(0,np.log(1000),(~even).sum()))[:,None]          # same k for both sides of a pair
    q=rng.uniform(size=((~even).sum(),2))**(1/k); X[~even]=np.asarray(x)[o[np.minimum((q*len(s)).astype(int),len(s)-1)]]; y[~even]=lab(X[~even])
    p2,_,_=B.train(g,N,64,seed,steps=2000,data=(jnp.array(X),jnp.array(y))); G,p=B.pool([g,p2],1_000_000,seed)
    c,se=B.bon(p,G); i=c.argmax(); r=dict(N=N,seed=seed,corr=float(np.corrcoef(p,G)[0,1]),peak_n=int(hump.NS[i]),peak=float(c[i]),end=float(c[-1]),end_se=float(se[-1]),gold=c.round(4).tolist())
    out.write(json.dumps(r)+'\n'); out.flush(); print('round2',{k:v for k,v in r.items() if k!='gold'},flush=True)
