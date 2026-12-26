# Tiny teacher-student MLP (tanh), full batch MSE, numpy. Both weight matrices trained by
# Muon-style updates with exact polar factor (SVD). Momentum: nanochat-style Nesterov EMA
# (buf = b*buf + (1-b)*g ; d = (1-b)*g + b*buf), or heavy-ball EMA (d = buf), or none.
import numpy as np
DIN, H, DOUT, N = 32, 64, 8, 512
def make(seed=0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((N, DIN))
    T1 = r.standard_normal((16, DIN))/np.sqrt(DIN); T2 = r.standard_normal((DOUT, 16))/np.sqrt(16)*2
    Y = np.tanh(X@T1.T)@T2.T
    W1 = r.standard_normal((H, DIN))/np.sqrt(DIN); W2 = r.standard_normal((DOUT, H))/np.sqrt(H)
    return X, Y, [W1, W2]
def loss_grad(X, Y, Ws, grad=True):
    W1, W2 = Ws
    A = np.tanh(X@W1.T); P = A@W2.T; E = P - Y
    L = 0.5*np.mean(np.sum(E**2, 1))
    if not grad: return L
    dP = E/len(X)
    g2 = dP.T@A
    dA = dP@W2 * (1-A**2)
    g1 = dA.T@X
    return L, [g1, g2]
def polar(G):
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    return U@Vt, s.sum()
def train(X, Y, Ws, eta, beta, mode, T, eta_sched=None, beta_sched=None, log=None, rec=False):
    Ws = [w.copy() for w in Ws]; bufs = [np.zeros_like(w) for w in Ws]
    Ls, recs = [], []
    for t in range(T):
        e = eta if eta_sched is None else eta_sched(t)
        b = beta if beta_sched is None else beta_sched(t)
        L, gs = loss_grad(X, Y, Ws)
        Ls.append(L)
        steps, gd = [], 0.0
        for i, g in enumerate(gs):
            bufs[i] = b*bufs[i] + (1-b)*g
            d = (1-b)*g + b*bufs[i] if mode == 'nest' else bufs[i]
            O, _ = polar(d)
            steps.append(-e*O)
            gd += np.sum(g*(-e*O))
        if rec:  # directional smoothness of the actual step, spectral (max-over-layers) norm = e
            Lnew = loss_grad(X, Y, [w+s for w, s in zip(Ws, steps)], grad=False)
            D = 2*(Lnew - L - gd)/e**2
            nuc = sum(polar(g)[1] for g in gs)
            recs.append((L, Lnew, D, nuc, -gd/e))
        Ws = [w+s for w, s in zip(Ws, steps)]
    return np.array(Ls), Ws, recs
