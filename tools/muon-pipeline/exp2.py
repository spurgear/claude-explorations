import sys; sys.path.insert(0,'.')
import numpy as np
from pe import *
rng = np.random.default_rng(0)
m,n = 3072,768   # c_fc-like tall matrix (out x in)
def make(alpha, rowsig=0.0, noise=0.0):
    U,_ = np.linalg.qr(rng.standard_normal((m,n))); V,_ = np.linalg.qr(rng.standard_normal((n,n)))
    s = np.arange(1,n+1)**(-alpha)
    G = (U*s)@V.T
    if rowsig: G = G*np.exp(rowsig*rng.standard_normal((m,1)))
    if noise: G = G + noise*np.linalg.norm(G)/np.sqrt(m*n)*rng.standard_normal((m,n))
    return G.astype(np.float32)
def sv(X): return np.linalg.svd(X.astype(np.float64), compute_uv=False)
def lev(X):  # row norms^2 of exact polar factor
    U,_,_ = np.linalg.svd(X.astype(np.float64), full_matrices=False); return (U**2).sum(1)
print("case | stable rank | frac sv/||G||F >=5e-4 | out sv: frac in [0.5,1.2], min, max | after NorMuon: max/min sv over top-90% | row-norm^2 CV before/after NorMuon")
for alpha,rowsig,noise in [(0,0,0),(0.5,0,0),(1.0,0,0),(1.5,0,0),(1.0,0,0.1),(1.0,1.0,0),(1.0,1.0,0.1),(0,1.0,0)]:
    G = make(alpha,rowsig,noise)
    s = sv(G); sr = (s**2).sum()/s[0]**2
    rel = s/np.linalg.norm(G.astype(np.float64))
    X = polar(G, PE, lowp=True)
    so = sv(X)
    Y,_ = normuon(X, -1)
    sy = sv(Y)/np.median(sv(Y))
    k = int(0.9*n)
    rn = (X.astype(np.float64)**2).sum(1); rny = (Y**2).sum(1)
    print(f"a={alpha} row={rowsig} noise={noise} | {sr:7.1f} | {np.mean(rel>=5e-4):.2f} | {np.mean((so>=0.5)&(so<=1.2)):.2f} {so.min():.3f} {so.max():.3f} | {sy[0]/sy[k-1]:.2f} | {rn.std()/rn.mean():.2f} / {rny.std()/rny.mean():.3f}")
