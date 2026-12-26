import numpy as np
from net import *
X, Y, W0 = make(0)
rt = np.random.default_rng(0); rt.standard_normal((N, DIN))
T1 = rt.standard_normal((16, DIN))/np.sqrt(DIN); T2 = rt.standard_normal((DOUT, 16))/np.sqrt(16)*2
teacher = lambda X: np.tanh(X@T1.T)@T2.T
r = np.random.default_rng(1)
Xte = r.standard_normal((4096, DIN)); Yte = teacher(Xte)
def online(Ws, T, eta_f, beta_f, mode="nest", seed=0, bufs=None, B=32, rec_every=50, noise=0.0):
    rr = np.random.default_rng(seed)
    Ws = [w.copy() for w in Ws]; bufs = [np.zeros_like(w) for w in Ws] if bufs is None else [b.copy() for b in bufs]
    tl = []
    for t in range(T):
        Xb = rr.standard_normal((B, DIN)); Yb = teacher(Xb) + noise*rr.standard_normal((B, DOUT))
        _, gs = loss_grad(Xb, Yb, Ws)
        e, b = eta_f(t), beta_f(t)
        for i, g in enumerate(gs):
            bufs[i] = b*bufs[i] + (1-b)*g
            d = (1-b)*g + b*bufs[i] if mode in ('nest', 'fro', 'sgd') else bufs[i]
            if mode == 'fro':   # Euclidean-normalised, same Frobenius size as a polar factor
                step = d/np.linalg.norm(d)*np.sqrt(min(d.shape))
            elif mode == 'sgd':  # plain (unnormalised) SGD with Nesterov EMA momentum
                step = d
            else:
                step = polar(d)[0]
            Ws[i] = Ws[i] - e*step
        if t % rec_every == 0 or t == T-1: tl.append(loss_grad(Xte, Yte, Ws, grad=False))
    return np.array(tl), Ws, bufs
_, Wstart, _ = online(W0, 4000, lambda t: 0.01, lambda t: 0.95, seed=99)
