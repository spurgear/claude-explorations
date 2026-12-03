import numpy as np, sys, time
rng = np.random.default_rng(0)

def knn(X, k, chunk=2048):
    N = X.shape[0]; sq = (X*X).sum(1); out = np.empty((N,k), dtype=np.int64)
    for s in range(0, N, chunk):
        e = min(N, s+chunk)
        D = sq[s:e,None] - 2*X[s:e]@X.T + sq[None,:]
        D[np.arange(e-s), np.arange(s,e)] = np.inf
        out[s:e] = np.argpartition(D, k, axis=1)[:, :k]
    return out

def mknn(A, B, k):
    na, nb = knn(A,k), knn(B,k)
    ov = np.array([len(np.intersect1d(x,y, assume_unique=True)) for x,y in zip(na,nb)])
    return ov.mean()/k

def gauss(N, d, sigma):
    z = rng.standard_normal((N,d))
    return z + sigma*rng.standard_normal((N,d)), z + sigma*rng.standard_normal((N,d))

