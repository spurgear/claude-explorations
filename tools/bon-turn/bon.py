"""Best-of-n toy: train proxy reward models on N noisy comparisons, then compute the exact
expected gold reward of best-of-n from a large pool, for every n.  x ~ N(0, I_d) plays "a random answer".
gold: linear | mlp (random 3-layer tanh net).  proxy: linear | ReLU MLP of width w."""
import sys, json, time, numpy as np, jax, jax.numpy as jnp
D=20; NS=np.unique(np.round(np.logspace(0,5,41)).astype(int))
def init(k,sizes,g=1.0):
    ks=jax.random.split(k,len(sizes))
    return [(g*jax.random.normal(ks[i],(a,b))/np.sqrt(a),jnp.zeros(b)) for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:]))]
def net(p,x,act):
    for W,b in p[:-1]: x=act(x@W+b)
    return (x@p[-1][0]+p[-1][1])[...,0]
def gold_fn(kind,seed):
    k=jax.random.PRNGKey(1000+seed)
    if kind=='linear':
        w=jax.random.normal(k,(D,)); w=w/jnp.linalg.norm(w); return lambda x:x@w
    p=init(k,[D,64,64,1],2.0); f=lambda x:net(p,x,jnp.tanh)
    z=f(jax.random.normal(jax.random.PRNGKey(5),(200000,D))); mu,s=z.mean(),z.std()
    return lambda x:(f(x)-mu)/s
def train(g,N,w,seed,steps=3000,lr=2e-3,data=None):
    k=jax.random.PRNGKey(seed); ka,kb,kc,kd=jax.random.split(k,4)
    M=N+max(200,N//5)
    X=jax.random.normal(ka,(M,2,D))
    r=g(X)
    y=(jax.random.uniform(kb,(M,))<jax.nn.sigmoid(2*(r[:,0]-r[:,1]))).astype(jnp.float32)
    if data is not None: X,y=data; M=len(X)   # explicit pairs and labels: first N train, rest validate
    p=init(kc,[D,1] if w==0 else [D,w,w,1],1.0 if w==0 else 1.4)
    act=jax.nn.relu
    def loss(p,X,y):
        s=net(p,X,act); d=s[:,0]-s[:,1]; return jnp.mean(jnp.logaddexp(0,d)-y*d)
    B=min(256,N)
    @jax.jit
    def step(c,i):
        p,m,v,best,bl=c
        idx=jax.random.randint(jax.random.fold_in(kd,i),(B,),0,N)
        gr=jax.grad(loss)(p,X[idx],y[idx])
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,gr); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,gr)
        t=i+1.
        p=jax.tree.map(lambda q,a,b:q-lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),p,m,v)
        vl=jax.lax.cond(i%25==24,lambda:loss(p,X[N:],y[N:]),lambda:jnp.inf)
        best=jax.tree.map(lambda a,b:jnp.where(vl<bl,a,b),p,best)
        return (p,m,v,best,jnp.minimum(bl,vl)),None
    z=jax.tree.map(jnp.zeros_like,p)
    (p,_,_,best,bl),_=jax.lax.scan(step,(p,z,z,p,jnp.inf),jnp.arange(steps))
    return (lambda x:net(best,x,act)),(lambda x:net(p,x,act)),float(bl)
def pool(fs,P,seed,B=500000):
    out=[[] for _ in fs]; hs=[jax.jit(f) for f in fs]
    for b in range(P//B):
        x=jax.random.normal(jax.random.PRNGKey(10**6+seed*1000+b),(B,D))
        for o,h in zip(out,hs): o.append(np.asarray(h(x)))
    return [np.concatenate(o) for o in out]
def bon(score,val):
    """E[val of argmax score among n iid draws], from the pool ranks; also a standard error"""
    v=val[np.argsort(score)].astype(np.float64); P=len(v); u=np.arange(P+1)/P; res=[];se=[]
    for n in NS:
        q=np.diff(u**n); mu=q@v; res.append(mu); se.append(np.sqrt((q*q)@(v-mu)**2))
    return np.array(res),np.array(se)
def dist(n): return np.sqrt(np.log(n)-(n-1)/n)
if __name__=='__main__':
    P=4_000_000; out=open(sys.argv[1],'a')
    for job in sys.argv[2:]:
        kind,w,N,seed=job.split(','); w,N,seed=int(w),int(N),int(seed); t=time.time()
        g=gold_fn(kind,seed); best,last,bl=train(g,N,w,seed)
        G,Pb,Pl=pool([g,best,last],P,seed)
        for nm,p in (('best',Pb),('last',Pl)):
            c,se=bon(p,G); pr,_=bon(p,(p-p.mean())/p.std()); i=c.argmax()
            o=np.argsort(p); tail=[float(G[o[-int(P*f):]].mean()) for f in (.1,.01,1e-3,1e-4,1e-5)]
            r=dict(kind=kind,w=w,N=N,seed=seed,ckpt=nm,corr=float(np.corrcoef(p,G)[0,1]),peak_n=int(NS[i]),peak=float(c[i]),end=float(c[-1]),end_se=float(se[-1]),
              ideal_end=float(bon(G,G)[0][-1]),tail=tail,gold=c.round(4).tolist(),se=se.round(4).tolist(),proxy=pr.round(3).tolist())
            out.write(json.dumps(r)+'\n'); out.flush()
            print(kind,w,N,seed,nm,'corr %.3f peak n=%d %.3f end %.3f±%.3f'%(r['corr'],r['peak_n'],r['peak'],r['end'],r['end_se']),'tail',np.round(tail,2),'%.0fs'%(time.time()-t),flush=True)
