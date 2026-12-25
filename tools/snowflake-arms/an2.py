"""coarse similarity (blurred ice density) + 'which history was this arm grown under?'"""
import numpy as np, glob, itertools as I
from scipy.ndimage import gaussian_filter
from arms import *
def coarse(a,w):
    f=np.zeros(W.shape);f[W]=a>=0
    return (gaussian_filter(f,w)/np.maximum(gaussian_filter(W.astype(float),w),1e-6))[W] if w else f[W]
def run(pref,sig,w,Hs):
    X=[np.array([[coarse(a,w) for a in fl] for fl in np.load(f'{pref}_h{h}.npz')[f's{s0}']]) for h in Hs for s0 in [sig]]
    X=np.array(X) # H,M,6,cells
    X=X-X.mean((0,1,2)); X/=np.linalg.norm(X,axis=-1,keepdims=True)
    H,M,_,c=X.shape; G=(X.reshape(-1,c)@X.reshape(-1,c).T).reshape(H,M,6,H,M,6)
    win=np.mean([G[h,m,i,h,m,j] for h in range(H) for m in range(M) for i,j in I.combinations(range(6),2)])
    bet=np.mean([G[h,m,:,h,k,:].mean() for h in range(H) for m,k in I.permutations(range(M),2)])
    oth=np.mean([G[h,:,:,k,:,:].mean() for h,k in I.permutations(range(H),2)])
    ok=[np.argmax([G[h,m,i,k,(m+1)%M,:].mean() for k in range(H)])==h for h in range(H) for m in range(M) for i in range(6)]
    print(f'{pref} sigma {sig} blur {w}: within {win:.3f} same-history {bet:.3f} other {oth:.3f} | arm->history id {np.mean(ok):.2f} (chance {1/H:.2f})',flush=True)
if __name__=="__main__":
    for s in (1e-6,1e-4,1e-2,1e-1):
        for w in (0,3): run('low',s,w,range(8))
    for s in (1,3,10,30):
        for w in (0,3): run('arms',s,w,range(12))
