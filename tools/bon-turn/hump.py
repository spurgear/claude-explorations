"""Gold with a hump (more is better up to a point): g = a z - b (z^2-1)/sqrt2 [+ c * random tanh net], z = x_0.
Which proxies over-optimise, and does the turning point move with the amount of training data?
Usage: hump.py out.jsonl gold,width,N,seed ...   (width 0 = linear proxy)"""
import sys,json,time,numpy as np,jax,jax.numpy as jnp
from scipy.stats import norm
import bon as B
B.NS=NS=np.unique(np.round(np.logspace(0,4,33)).astype(int)); d=B.dist(NS)
def gold(kind,seed):
    zs=float(kind[4:]) if kind.startswith('hump') and len(kind)>4 else 2.0   # 'hump2.5' puts the peak at z = 2.5
    b=1/np.sqrt(1+2*zs*zs); a=np.sqrt(1-b*b)      # gold peaks at z = a/(sqrt2 b) = zs
    h=lambda x:a*x[...,0]-b*(x[...,0]**2-1)/np.sqrt(2)
    if kind.startswith('hump'): return h
    f=B.gold_fn('mlp',seed); return lambda x:.7*h(x)+.714*f(x)
def recal(p,G,K,how,rng,noise=.5):
    """label K pool items, fit gold ~ quadratic in the proxy's normal score, re-rank by the fit"""
    P=len(p); r=np.empty(P); r[np.argsort(p)]=(np.arange(P)+.5)/P; z=norm.ppf(r)
    if how=='random': i=rng.integers(0,P,K)
    else: i=np.argsort(p)[-np.maximum(1,(P*np.exp(-rng.uniform(0,np.log(1e4),K))).astype(int))]
    co=np.polyfit(z[i],G[i]+noise*rng.normal(size=K),2); return np.polyval(co,z)
if __name__=='__main__':
    out=open(sys.argv[1],'a')
    for job in sys.argv[2:]:
        kind,w,N,seed=job.split(','); w,N,seed=int(w),int(N),int(seed); t=time.time()
        g=gold(kind,seed); best,_,bl=B.train(g,N,w,seed,steps=2000)
        G,p,z=B.pool([g,best,lambda x:x[...,0]],1_000_000,seed); c,se=B.bon(p,G); i=c.argmax()
        k=(NS<=1000); A=np.stack([d,-d*d],1)[k]; al,be=np.linalg.lstsq(A,c[k],rcond=None)[0]
        rms=float(np.sqrt(np.mean((A@[al,be]-c[k])**2)))
        rng=np.random.default_rng(seed)
        rc={f'{h}{K}':np.mean([B.bon(recal(p,G,K,h,rng),G)[0] for _ in range(5)],0).round(3).tolist() for h in('random','tail') for K in(100,)}
        r=dict(kind=kind,w=w,N=N,seed=seed,corr=float(np.corrcoef(p,G)[0,1]),peak_n=int(NS[i]),peak=float(c[i]),end=float(c[-1]),end_se=float(se[-1]),
          alpha=al,beta=be,fit_rms=rms,z_end=float(B.bon(p,z)[0][-1]),ideal=B.bon(G,G)[0].round(3).tolist(),gold=c.round(4).tolist(),recal=rc)
        out.write(json.dumps(r)+'\n'); out.flush()
        print(kind,w,N,seed,'corr %.3f peak n=%d %.3f end %.3f±%.3f a %.2f b %.2f rms %.3f z_end %.2f'%(r['corr'],r['peak_n'],r['peak'],r['end'],r['end_se'],al,be,rms,r['z_end']),
          'recal end',{k:v[-1] for k,v in rc.items()},'%.0fs'%(time.time()-t),flush=True)
