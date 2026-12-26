# E3: online (fresh teacher samples each step, like pretraining), batch B. Plateau population loss at
# constant LR for each Nesterov beta, and how much of the cooldown gain a momentum-only warmdown
# (0.97 -> 0.90, nanochat's schedule) recovers at constant LR.
import numpy as np, json, sys
from net import *
B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
r = np.random.default_rng(1)
X, Y, W0 = make(0)
rt = np.random.default_rng(0); rt.standard_normal((N, DIN))
T1 = rt.standard_normal((16, DIN))/np.sqrt(DIN); T2 = rt.standard_normal((DOUT, 16))/np.sqrt(16)*2
teacher = lambda X: np.tanh(X@T1.T)@T2.T
assert np.allclose(teacher(X), Y)
Xte = r.standard_normal((4096, DIN)); Yte = teacher(Xte)
def online(Ws, T, eta_f, beta_f, mode='nest', seed=0, bufs=None):
    rr = np.random.default_rng(seed)
    Ws = [w.copy() for w in Ws]; bufs = [np.zeros_like(w) for w in Ws] if bufs is None else [b.copy() for b in bufs]
    tl = []
    for t in range(T):
        Xb = rr.standard_normal((B, DIN)); Yb = teacher(Xb)
        _, gs = loss_grad(Xb, Yb, Ws)
        e, b = eta_f(t), beta_f(t)
        for i, g in enumerate(gs):
            bufs[i] = b*bufs[i] + (1-b)*g
            d = (1-b)*g + b*bufs[i] if mode == 'nest' else bufs[i]
            Ws[i] = Ws[i] - e*polar(d)[0]
        if t % 50 == 0 or t == T-1: tl.append(loss_grad(Xte, Yte, Ws, grad=False))
    return np.array(tl), Ws, bufs
# shared start
_, Wstart, _ = online(W0, 4000, lambda t: 0.01, lambda t: 0.95, seed=99)
out = []
eta = 0.005
for beta in [0.0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.99]:
    tl, W, bufs = online(Wstart, 4000, lambda t: eta, lambda t: beta, seed=1)
    plateau = tl[-30:].mean()
    d = dict(B=B, eta=eta, beta=beta, plateau=float(plateau))
    out.append(d); print(json.dumps(d), flush=True)
    if beta == 0.97:
        W97, b97 = W, bufs
# warmdowns from the beta=0.97 plateau, 3000 steps
K = 3000
for name, ef, bf in [
    ('constant', lambda t: eta, lambda t: 0.97),
    ('momentum 0.97->0.90 only', lambda t: eta, lambda t: 0.97 - 0.07*t/K),
    ('momentum 0.97->0.50 only', lambda t: eta, lambda t: 0.97 - 0.47*t/K),
    ('LR ->0 only', lambda t: eta*(1-t/K), lambda t: 0.97),
    ('LR ->0 and momentum ->0.90 (nanochat)', lambda t: eta*(1-t/K), lambda t: 0.97 - 0.07*t/K),
    ('LR ->0, momentum 0.97->0.99', lambda t: eta*(1-t/K), lambda t: 0.97 + 0.02*t/K)]:
    tl, _, _ = online(W97, K, ef, bf, seed=2, bufs=b97)
    d = dict(B=B, warmdown=name, final=float(tl[-5:].mean()), start=float(tl[0]))
    out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open(f'e3_B{B}.json', 'w'))
