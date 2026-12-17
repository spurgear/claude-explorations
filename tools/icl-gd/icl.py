# In-context linear regression with L-layer linear transformers (Ahn et al. style).
# Variant 'gd': only the label channel is written (=> preconditioned GD per layer).
# Variant 'full': all channels written (x tokens can be transformed too).
import sys, json, jax, jax.numpy as jnp, numpy as np
from functools import partial
d, n = 5, 20
def sample(key, B, kappa, noise=0.01):
    k1,k2,k3,k4,k5 = jax.random.split(key,5)
    A = jax.random.normal(k1,(B,d,d)); U,_ = jnp.linalg.qr(A)
    lam = jnp.exp(jax.random.uniform(k2,(B,d))*jnp.log(1/kappa))  # in [1/kappa,1]
    S = jnp.einsum('bij,bj,bkj->bik',U,jnp.sqrt(lam),U)
    X = jnp.einsum('bnd,bed->bne', jax.random.normal(k3,(B,n+1,d)), S)
    w = jax.random.normal(k4,(B,d))
    y = jnp.einsum('bnd,bd->bn',X,w) + noise*jax.random.normal(k5,(B,n+1))
    return X, y
def init(key, L, scale=0.01):
    ks = jax.random.split(key, 2*L)
    return [dict(P=scale*jax.random.normal(ks[2*i],(d+1,d+1)), Q=scale*jax.random.normal(ks[2*i+1],(d+1,d+1))) for i in range(L)]
def mask(p, variant):
    if variant=='full': return p
    P = jnp.zeros_like(p['P']).at[d,:].set(p['P'][d,:])   # write only label row
    Q = jnp.zeros_like(p['Q']).at[:d,:d].set(p['Q'][:d,:d]) # attend on x only
    return dict(P=P,Q=Q)
def forward(params, X, y, variant, return_all=False):
    Z = jnp.concatenate([X, y[...,None]], -1)       # B,n+1,d+1
    Z = Z.at[:,-1,d].set(0.)
    outs=[]
    for p in params:
        p = mask(p, variant)
        K = Z[:,:n]                                  # context tokens are keys/values
        attn = jnp.einsum('bqi,ij,bkj->bqk', Z, p['Q'], K)/n
        Z = Z + jnp.einsum('bqk,bkj,ij->bqi', attn, K, p['P'])
        outs.append(Z[:,-1,d])
    return outs if return_all else outs[-1]
def loss(params, X, y, variant):
    return jnp.mean((forward(params,X,y,variant) - y[:,-1])**2)
def train(L, variant, kappa, steps, seed, lr=3e-3, B=512):
    key = jax.random.PRNGKey(seed)
    params = init(key, L)
    # set a sensible GD-like start for stability: Q~ -eta I on x block, P label row
    import optax
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, 0.01)); st = opt.init(params)
    @jax.jit
    def step(params, st, key):
        X,y = sample(key,B,kappa)
        l,g = jax.value_and_grad(loss)(params,X,y,variant)
        g = jax.tree_util.tree_map(lambda a: jnp.clip(a,-1,1), g)
        u,st = opt.update(g,st,params); return optax.apply_updates(params,u), st, l
    for t in range(steps):
        key,k = jax.random.split(key)
        params, st, l = step(params, st, k)
    return params
def gd_baseline(X,y,Lmax,etas):
    Xc, yc = X[:,:n], y[:,:n]
    res={}
    for eta in etas:
        w = jnp.zeros((X.shape[0],d)); errs=[]
        for k in range(Lmax):
            r = yc - jnp.einsum('bnd,bd->bn',Xc,w)
            w = w + eta*jnp.einsum('bnd,bn->bd',Xc,r)/n
            errs.append(float(jnp.mean((jnp.einsum('bd,bd->b',X[:,-1],w)-y[:,-1])**2)))
        res[eta]=errs
    return [min(res[e][k] for e in etas) for k in range(Lmax)]
def ols(X,y):
    Xc,yc=X[:,:n],y[:,:n]
    w = jnp.linalg.solve(jnp.einsum('bnd,bne->bde',Xc,Xc)+1e-9*jnp.eye(d), jnp.einsum('bnd,bn->bd',Xc,yc)[...,None])[...,0]
    return float(jnp.mean((jnp.einsum('bd,bd->b',X[:,-1],w)-y[:,-1])**2))
if __name__=='__main__':
    kappa=float(sys.argv[1]); steps=int(sys.argv[2]); seed=int(sys.argv[3]); Ls=[int(a) for a in sys.argv[4].split(',')]
    Xt,yt = sample(jax.random.PRNGKey(999),8192,kappa)
    base = float(jnp.mean(yt[:,-1]**2))
    print(json.dumps(dict(kind='baselines',kappa=kappa,zero=base,ols=ols(Xt,yt),
        gd=gd_baseline(Xt,yt,8,list(np.geomspace(0.1,3,30))))),flush=True)
    for v in ['gd','full']:
        for L in Ls:
            p = train(L,v,kappa,steps,seed)
            per = [float(jnp.mean((o-yt[:,-1])**2)) for o in forward(p,Xt,yt,v,True)]
            print(json.dumps(dict(kind='model',variant=v,L=L,kappa=kappa,seed=seed,mse=per[-1],per_layer=per)),flush=True)
