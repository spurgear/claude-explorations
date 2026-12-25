"""Reiter-style snow crystal on a hex grid (axial coordinates), with a shared
history of vapour supply gamma(t) and optional independent per-cell noise.

s >= 1 is ice. Ice and its neighbours ("receptive" cells) keep their water and gain
gamma each step; all other cells diffuse. Cells at the rim are held at beta."""
import numpy as np
from numba import njit

DQ = np.array([1, 0, -1, -1, 0, 1]); DR = np.array([0, 1, 1, 0, -1, -1])

@njit(cache=True)
def grow(R, beta, alpha, gam, seg, sigma, seed, stop, t0=0, t1=10**9, mult=np.ones((1, 1))):
    """gam[k] is the supply during segment k (seg steps each). sigma: relative size of
    the noise on each receptive cell's gain. Stops at radius `stop` or end of history.
    Noise acts only for t0 < t <= t1. mult: optional per-cell multiplier on the gain.
    Returns the freezing step of every cell (-1 = never) and the final step."""
    np.random.seed(seed)
    dq = np.array([1, 0, -1, -1, 0, 1]); dr = np.array([0, 1, 1, 0, -1, -1])
    N = 2*R + 1
    s = np.full((N, N), beta); u = np.empty((N, N)); T = np.full((N, N), -1)
    rec = np.zeros((N, N), np.bool_); inside = np.zeros((N, N), np.bool_)
    for i in range(N):
        for j in range(N):
            q = i-R; r = j-R
            inside[i, j] = max(abs(q), abs(r), abs(q+r)) < R
    s[R, R] = 1.0; T[R, R] = 0; rec[R, R] = True
    for k in range(6): rec[R+dq[k], R+dr[k]] = True
    steps = len(gam)*seg; hasm = mult.shape[0] == N
    for t in range(1, steps+1):
        g = gam[(t-1)//seg]; sg = sigma if t0 < t <= t1 else 0.0
        for i in range(N):
            for j in range(N):
                u[i, j] = 0.0 if rec[i, j] else s[i, j]
        done = False
        for i in range(1, N-1):
            for j in range(1, N-1):
                if not inside[i, j]: continue
                m = 0.0
                for k in range(6): m += u[i+dq[k], j+dr[k]]
                v = u[i, j] + alpha/2*(m/6 - u[i, j])
                if rec[i, j]:
                    if T[i, j] >= 0: continue
                    gg = g*mult[i, j] if hasm else g
                    v += s[i, j] + (gg*(1 + sg*np.random.randn()) if sg > 0 else gg)
                s[i, j] = v
        for i in range(1, N-1):
            for j in range(1, N-1):
                if inside[i, j] and T[i, j] < 0 and s[i, j] >= 1.0:
                    T[i, j] = t
                    for k in range(6): rec[i+dq[k], j+dr[k]] = True
                    q = i-R; r = j-R
                    if max(abs(q), abs(r), abs(q+r)) >= stop: done = True
        if done: break
    return T, t

def rot(A, n=1):
    """Rotate a (2R+1)^2 axial array by n*60 degrees."""
    R = A.shape[0]//2
    q, r = np.mgrid[-R:R+1, -R:R+1]
    for _ in range(n % 6): q, r = -r, q+r
    ok = (abs(q) <= R) & (abs(r) <= R)
    out = np.full_like(A, -1)
    out[ok] = A[q[ok]+R, r[ok]+R]
    return out

def show(T, path):
    from PIL import Image
    R = T.shape[0]//2; S = 700; sc = 2.05*R/S
    y, x = np.mgrid[0:S, 0:S]; x = (x-S/2)*sc; y = (y-S/2)*sc
    r = np.rint(y/(np.sqrt(3)/2)).astype(int); q = np.rint(x - r/2).astype(int)
    ok = (abs(q) <= R) & (abs(r) <= R); im = np.zeros((S, S), np.uint8)
    v = T[(q+R).clip(0, 2*R), (r+R).clip(0, 2*R)]
    im[ok & (v >= 0)] = (90 + 165*v[ok & (v >= 0)]/max(1, T.max())).astype(np.uint8)
    Image.fromarray(im).save(path)
