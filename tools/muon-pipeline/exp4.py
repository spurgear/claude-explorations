import sys; sys.path.insert(0,'.')
import numpy as np
from pe import *
rng = np.random.default_rng(1)
m,n=768,3072  # wide, c_proj-like (out x in)
U,_=np.linalg.qr(rng.standard_normal((m,m))); Vt,_=np.linalg.qr(rng.standard_normal((n,m)))
G=((U*np.arange(1,m+1)**-1.0)@Vt.T)*np.exp(1.0*rng.standard_normal((1,n)))  # heterogeneous input features
X=polar(G.astype(np.float32),PE,lowp=True).astype(np.float64)
r=(X**2).sum(1); c=(X**2).sum(0)
print(f"wide polar output: row-norm^2 CV {r.std()/r.mean():.3f}, col-norm^2 CV {c.std()/c.mean():.3f}")
for name,rd in [('row-normalize (NorMuon paper, per neuron)',-1),('col-normalize (nanochat, long dim)',-2)]:
    Y,_=normuon(X.astype(np.float32),rd); s=np.linalg.svd(Y,compute_uv=False); rr=(Y**2).sum(1); cc=(Y**2).sum(0)
    print(f"{name}: sv max/min {s[0]/s[-1]:.2f}, row CV {rr.std()/rr.mean():.3f}, col CV {cc.std()/cc.mean():.3f}")
