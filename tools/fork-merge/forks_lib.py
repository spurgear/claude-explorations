import numpy as np
from lmc import forward, DIN, NC
def teacher_w(seed=0):
    r = np.random.default_rng(seed)
    return r.normal(size=(DIN, 64)) / np.sqrt(DIN), r.normal(size=(64, NC)) / 8
W1, W2 = teacher_w()
u = np.zeros(DIN, np.float32); u[0] = 1
def domain(s, sign, n, seed):
    r = np.random.default_rng(seed)
    X = (r.normal(size=(n, DIN)) + sign * s * u).astype(np.float32)
    return X, np.argmax(np.maximum(X @ W1, 0) @ W2, 1)

def ens_loss_acc(ps, X, y):
    P = 0
    for p in ps:
        z = forward(p, X)[-1]; z = z - z.max(1, keepdims=True); e = np.exp(z); P = P + e / e.sum(1, keepdims=True)
    P /= len(ps); return -np.log(P[np.arange(len(y)), y] + 1e-12).mean(), (P.argmax(1) == y).mean()

def delta(a, b): return [{k: a[i][k] - b[i][k] for k in a[i]} for i in range(len(a))]
def addd(p, ds, c=1.0): return [{k: p[i][k] + c * sum(d[i][k] for d in ds) for k in p[i]} for i in range(len(p))]

