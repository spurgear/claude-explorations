"""Do a flake's six arms resemble each other more than arms of a *different* flake
grown under the same history? usage: arms.py job njobs"""
import sys, json, numpy as np
from flake import grow, rot
R, STOP, BETA, SEG, CORE = 130, 100, 0.45, 100, 10
def history(h):
    return np.exp(np.random.default_rng(h).uniform(np.log(2e-4), np.log(8e-3), 60))
q, r = np.mgrid[-R:R+1, -R:R+1]
x = q + r/2; y = r*np.sqrt(3)/2; ang = np.degrees(np.arctan2(y, x))
rad = np.maximum(np.maximum(abs(q), abs(r)), abs(q+r))
W = (abs(ang) < 30) & (rad > CORE) & (rad < R)
def arms(T): return np.array([rot(T, k)[W] for k in range(6)])   # freezing times
def nsteps(h):
    return grow(R, BETA, 1.0, history(h), SEG, 0.0, 0, STOP)[1]
def noisy(h, n, sigma, seed):
    """same history, exactly n steps"""
    g = np.repeat(history(h), SEG)[:n]
    return grow(R, BETA, 1.0, g, 1, sigma, seed, R-2)[0]
if __name__ == "__main__":
    job, nj = int(sys.argv[1]), int(sys.argv[2])
    H, M, SIG = 12, 5, [0, 1, 3, 10, 30]
    for h in range(job, H, nj):
        n = nsteps(h); np.savez_compressed(f"arms_h{h}.npz", n=n,
            **{f"s{s}": np.array([arms(noisy(h, n, float(s), 1000*h+m)) for m in range(1 if s == 0 else M)], np.int16) for s in SIG})
        print(h, n, flush=True)
