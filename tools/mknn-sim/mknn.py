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

def clusters(N, d, C, spread):
    # shared cluster label only; within-cluster positions independent in A and B
    lab = rng.integers(0, C, N)
    cA = rng.standard_normal((C,d))*10; cB = rng.standard_normal((C,d))*10
    return cA[lab] + spread*rng.standard_normal((N,d)), cB[lab] + spread*rng.standard_normal((N,d))

k = 10
Ns = [2**p for p in range(9, 17)]  # 512 .. 65536
print("case,N,overlap,enrichment,predicted_plateau", flush=True)
for name, gen, pred in [
    ("gauss d=2 sigma=0.5", lambda N: gauss(N,2,0.5), None),
    ("gauss d=4 sigma=0.5", lambda N: gauss(N,4,0.5), None),
    ("gauss d=8 sigma=1.0", lambda N: gauss(N,8,1.0), None),
    ("gauss d=2 sigma=0.2", lambda N: gauss(N,2,0.2), None),
    ("clusters C=50 d=8", lambda N: clusters(N,8,50,1.0), 50.0),
]:
    if pred is None:
        d = int(name.split("d=")[1].split()[0]); s = float(name.split("sigma=")[1])
        rho = 1/(1+s*s); pred = (1-rho**2)**(-d)
    for N in Ns:
        A,B = gauss(1,1,1) if False else gen(N)
        o = mknn(A,B,k); E = o*(N-1)/k
        print(f"{name},{N},{o:.4f},{E:.1f},{pred:.1f}", flush=True)
