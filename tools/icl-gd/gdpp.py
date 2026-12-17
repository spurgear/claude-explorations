# GD++ as a structured linear transformer: each layer does a GD step on labels (eta_l)
# and transforms all inputs x <- (I - gamma_l * Sigma_hat) x (gamma_l=0 => plain GD). Tune the 2L scalars.
import sys, json, jax, jax.numpy as jnp, optax
sys.path.insert(0,'/home/user/icl'); import icl
from icl import d,n
kappa=float(sys.argv[1]); mode=sys.argv[2]   # 'gd' or 'gdpp'
def run(params,X,y,trace=False):
    eta,gam = params
    if mode=='gd': gam = jnp.zeros_like(gam)
    Xc,xq = X[:,:n],X[:,-1]; r=y[:,:n]; q=jnp.zeros(X.shape[0]); ratios=[]
    for l in range(eta.shape[0]):
        g = jnp.einsum('bnd,bn->bd',Xc,r)/n
        r = r - eta[l]*jnp.einsum('bnd,bd->bn',Xc,g); q = q + eta[l]*jnp.einsum('bd,bd->b',xq,g)
        S = jnp.einsum('bnd,bne->bde',Xc,Xc)/n
        Xc = Xc - gam[l]*jnp.einsum('bnd,bde->bne',Xc,S); xq = xq - gam[l]*jnp.einsum('bd,bde->be',xq,S)
        if trace:
            s=jnp.linalg.svd(Xc,compute_uv=False); ratios.append(float(jnp.median(s[:,0]/s[:,-1])))
    mse=jnp.mean((q-y[:,-1])**2)
    return (mse,ratios) if trace else mse
Xt,yt=icl.sample(jax.random.PRNGKey(999),8192,kappa)
s=jnp.linalg.svd(Xt[:,:n],compute_uv=False); r0=float(jnp.median(s[:,0]/s[:,-1]))
for L in [1,2,3,4,5,6,8]:
    best=None
    for eta0,g0 in [(0.5,0.1),(1.0,0.2),(0.3,0.05)]:
        params=(jnp.full((L,),eta0),jnp.full((L,),g0))
        sched=optax.cosine_decay_schedule(0.03,3000,0.01)
        opt=optax.chain(optax.clip_by_global_norm(1.0),optax.adam(sched)); st=opt.init(params)
        f=jax.jit(jax.value_and_grad(lambda p,X,y: jnp.log(run(p,X,y))))
        for t in range(3000):
            X,y=icl.sample(jax.random.PRNGKey(t),1024,kappa)
            l,g=f(params,X,y); u,st=opt.update(g,st,params); params=optax.apply_updates(params,u)
        v,rat=run(params,Xt,yt,trace=True); v=float(v)
        if v==v and (best is None or v<best[0]): best=(v,params,rat)
    v,p,rat=best
    print(json.dumps(dict(kappa=kappa,mode=mode,L=L,mse=v,ratio0=r0,sigma_ratio_after_layer=[round(x,3) for x in rat],
        eta=[round(float(e),3) for e in p[0]],gamma=[round(float(e),3) for e in p[1]] if mode=='gdpp' else None)),flush=True)
