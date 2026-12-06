# Check which maps R (q -> R q, k -> R k) leave nanochat-style scores unchanged:
# score = <norm(rope(q, t1)), norm(rope(k, t2))>, rope on (i, i+64) pairs as in nanochat apply_rotary_emb.
import numpy as np
r = np.random.default_rng(0); D = 128; d = D // 2
inv = 1.0 / (10000 ** (np.arange(0, D, 2) / D))
def rope(x, t):
    c, s = np.cos(t * inv), np.sin(t * inv); x1, x2 = x[:d], x[d:]
    return np.concatenate([x1 * c + x2 * s, -x1 * s + x2 * c])
def norm(x): return x / np.sqrt((x ** 2).mean())
def score(q, k, t1, t2): return norm(rope(q, t1)) @ norm(rope(k, t2))
def maxdiff(Rq, Rk):
    out = 0
    for _ in range(50):
        q, k = r.normal(size=D), r.normal(size=D); t1, t2 = r.integers(0, 2048, 2)
        out = max(out, abs(score(q, k, t1, t2) - score(Rq @ q, Rk @ k, t1, t2)))
    return out
Q, _ = np.linalg.qr(r.normal(size=(D, D)))
print("random orthogonal R:", maxdiff(Q, Q))
th = r.uniform(0, 2 * np.pi, d); B = np.zeros((D, D))
for i in range(d):
    c, s = np.cos(th[i]), np.sin(th[i]); B[i, i] = c; B[i, i + d] = -s; B[i + d, i] = s; B[i + d, i + d] = c
print("per-pair 2D rotations:", maxdiff(B, B))
A = r.normal(size=(D, D)); print("invertible A, A^-T (plain-attention symmetry):", maxdiff(A, np.linalg.inv(A).T))
print("per-head scale 3x on q only:", maxdiff(3 * np.eye(D), np.eye(D)))
