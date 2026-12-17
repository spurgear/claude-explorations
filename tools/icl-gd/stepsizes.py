# Best L-step GD with per-step tuned step sizes (the ceiling for the 'gd' variant if preconditioners are scalar)
import sys, json, jax, jax.numpy as jnp, optax
sys.path.insert(0,'/home/user/icl'); import icl
from icl import d,n
kappa=float(sys.argv[1])
def run(etas,X,y):
    Xc,yc=X[:,:n],y[:,:n]; w=jnp.zeros((X.shape[0],d))
    for e in etas:
        w = w + e*jnp.einsum('bnd,bn->bd',Xc,yc-jnp.einsum('bnd,bd->bn',Xc,w))/n
    return jnp.mean((jnp.einsum('bd,bd->b',X[:,-1],w)-y[:,-1])**2)
Xt,yt=icl.sample(jax.random.PRNGKey(999),8192,kappa)
for L in range(1,9):
    best=None
    for init in [0.3,0.6,1.0]:
        etas=jnp.full((L,),init)*jnp.linspace(0.5,1.5,L)
        opt=optax.adam(0.02); st=opt.init(etas)
        f=jax.jit(jax.value_and_grad(run))
        for t in range(1500):
            X,y=icl.sample(jax.random.PRNGKey(t),2048,kappa)
            l,g=f(etas,X,y); u,st=opt.update(g,st); etas=optax.apply_updates(etas,u)
        v=float(run(etas,Xt,yt))
        if best is None or v<best[0]: best=(v,[round(float(e),3) for e in etas])
    print(json.dumps(dict(kappa=kappa,L=L,mse=best[0],etas=best[1])),flush=True)
