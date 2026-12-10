# Toy: matrix linear regression with power-law input spectrum, minibatch noise.
# Sweep WSD cooldown fraction x base LR for SGD, Adam, Muon (SVD orthogonalisation).
import numpy as np, sys, json, itertools
from multiprocessing import Pool
n, m, B, T = 64, 32, 16, 3000
ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
FINAL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
lam = np.arange(1, n+1) ** -ALPHA; lam /= lam.sum() / 4  # trace 4
def setup(seed):
    r = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(r.standard_normal((n, n)))
    S = (Q * lam) @ Q.T
    Ws = r.standard_normal((m, n))
    return r, Q, S, Ws
def sched(t, c):
    cd = int(round(c * T))
    if cd == 0 or t < T - cd: return 1.0
    p = (T - t) / cd
    return p + (1 - p) * FINAL
def orth(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False); return U @ Vt
def run(args):
    opt, c, lr, seed = args
    r, Q, S, Ws = setup(seed)
    W = np.zeros((m, n)); mom = np.zeros_like(W); v = np.zeros_like(W)
    sq = np.sqrt(lam)
    for t in range(T):
        X = (r.standard_normal((B, n)) * sq) @ Q.T
        Y = X @ Ws.T + SIGMA * r.standard_normal((B, m))
        G = (X @ W.T - Y).T @ X / B
        eta = lr * sched(t, c)
        if opt == 'sgd':
            mom = 0.9 * mom + G; W -= eta * mom
        elif opt == 'adam':
            mom = 0.9 * mom + 0.1 * G; v = 0.999 * v + 0.001 * G * G
            mh = mom / (1 - 0.9 ** (t+1)); vh = v / (1 - 0.999 ** (t+1))
            W -= eta * mh / (np.sqrt(vh) + 1e-8)
        elif opt == 'muon':
            mom = 0.95 * mom + G; W -= eta * orth(0.95 * mom + G)
        if not np.isfinite(W).all(): return (opt, c, lr, seed, np.inf)
    E = W - Ws
    return (opt, c, lr, seed, 0.5 * np.trace(E @ S @ E.T))
if __name__ == '__main__':
    cs = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    grids = {'sgd': np.geomspace(0.005, 0.5, 13), 'adam': np.geomspace(1e-3, 0.1, 13), 'muon': np.geomspace(2e-3, 0.2, 13)}
    jobs = [(o, c, lr, s) for o in grids for c in cs for lr in grids[o] for s in range(4)]
    with Pool(4) as p: res = p.map(run, jobs, chunksize=4)
    out = {}
    for o, c, lr, s, L in res: out.setdefault((o, c, lr), []).append(L)
    for o in grids:
        print(f"== {o}  (alpha={ALPHA}, sigma={SIGMA}, final={FINAL})")
        for c in cs:
            row = [(np.mean(out[(o, c, lr)]), lr) for lr in grids[o]]
            best = min(row)
            i = [x[1] for x in row].index(best[1])
            edge = ' EDGE' if i in (0, len(row)-1) else ''
            print(f"  cd={c:<5} best loss {best[0]:.5f} at lr {best[1]:.4g}{edge}")
