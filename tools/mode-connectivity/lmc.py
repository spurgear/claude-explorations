# Linear mode connectivity on a toy task, numpy only.
# MLP: 32 -> H -> H -> 10, ReLU, trained with Adam on labels from a random teacher MLP.
import numpy as np
from scipy.optimize import linear_sum_assignment

DIN, NC = 32, 10
def teacher(seed=0, n=60000):
    r = np.random.default_rng(seed)
    W1 = r.normal(size=(DIN, 64)) / np.sqrt(DIN); W2 = r.normal(size=(64, NC)) / 8
    X = r.normal(size=(n, DIN)).astype(np.float32)
    y = np.argmax(np.maximum(X @ W1, 0) @ W2, 1)
    return X[:50000], y[:50000], X[50000:], y[50000:]

def init(H, seed):
    r = np.random.default_rng(seed)
    sz = [(DIN, H), (H, H), (H, NC)]
    return [dict(W=(r.normal(size=s) * np.sqrt(2 / s[0])).astype(np.float32), b=np.zeros(s[1], np.float32)) for s in sz]

def forward(p, X, keep=False):
    acts = [X]; h = X
    for i, l in enumerate(p):
        z = h @ l['W'] + l['b']
        h = np.maximum(z, 0) if i < len(p) - 1 else z
        acts.append(h)
    return acts

def loss_acc(p, X, y):
    z = forward(p, X)[-1]; z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y].mean(), (z.argmax(1) == y).mean()

def grads(p, X, y):
    acts = forward(p, X); z = acts[-1]; z = z - z.max(1, keepdims=True)
    P = np.exp(z); P /= P.sum(1, keepdims=True); P[np.arange(len(y)), y] -= 1; d = P / len(y)
    g = [None] * len(p)
    for i in reversed(range(len(p))):
        g[i] = dict(W=acts[i].T @ d, b=d.sum(0))
        if i: d = (d @ p[i]['W'].T) * (acts[i] > 0)
    return g

def train(p, X, y, steps, seed, lr=2e-3, bs=128, state=None, ckpt_every=None):
    r = np.random.default_rng(seed)
    if state is None:
        state = dict(t=0, m=[{k: np.zeros_like(v) for k, v in l.items()} for l in p],
                     v=[{k: np.zeros_like(v) for k, v in l.items()} for l in p])
    ckpts = []
    for s in range(steps):
        idx = r.integers(0, len(X), bs); g = grads(p, X[idx], y[idx]); state['t'] += 1; t = state['t']
        for l, gl, m, v in zip(p, g, state['m'], state['v']):
            for k in l:
                m[k] = 0.9 * m[k] + 0.1 * gl[k]; v[k] = 0.999 * v[k] + 0.001 * gl[k] ** 2
                l[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if ckpt_every and (s + 1) % ckpt_every == 0: ckpts.append(copy(p))
    return (p, state, ckpts) if ckpt_every else (p, state)

def copy(p): return [{k: v.copy() for k, v in l.items()} for l in p]
def lerp(a, b, t): return [{k: (1 - t) * la[k] + t * lb[k] for k in la} for la, lb in zip(a, b)]
def avg(ps): return [{k: np.mean([q[i][k] for q in ps], 0) for k in ps[0][i]} for i in range(len(ps[0]))]

def barrier(a, b, X, y, n=11):
    L = [loss_acc(lerp(a, b, t), X, y) for t in np.linspace(0, 1, n)]
    ls = np.array([l for l, _ in L]); acc = np.array([c for _, c in L])
    ts = np.linspace(0, 1, n)
    return (ls - ((1 - ts) * ls[0] + ts * ls[-1])).max(), ls, acc

def permute(p, perms):
    q = copy(p)
    for i, P in enumerate(perms):   # P permutes hidden units of layer i output
        q[i]['W'] = q[i]['W'][:, P]; q[i]['b'] = q[i]['b'][P]; q[i + 1]['W'] = q[i + 1]['W'][P, :]
    return q

def weight_match(a, b, iters=20, seed=0):
    """Git Re-Basin weight matching (coordinate descent over layers)."""
    H = [a[i]['W'].shape[1] for i in range(len(a) - 1)]
    perms = [np.arange(h) for h in H]; r = np.random.default_rng(seed)
    for _ in range(iters):
        changed = False
        for i in r.permutation(len(H)):
            # cost: similarity of unit j in a with unit k in b, over incoming + outgoing weights
            Win_b = b[i]['W'] if i == 0 else b[i]['W'][perms[i - 1], :]
            Wout_b = b[i + 1]['W'] if i + 1 == len(H) else b[i + 1]['W'][:, perms[i + 1]]
            S = a[i]['W'].T @ Win_b + np.outer(a[i]['b'], b[i]['b']) + a[i + 1]['W'] @ Wout_b.T
            _, c = linear_sum_assignment(-S)
            if not np.array_equal(c, perms[i]): changed = True
            perms[i] = c
        if not changed: break
    return permute(b, perms)

def act_match(a, b, X):
    perms = []
    for i in range(len(a) - 1):
        bb = permute(b, perms + [np.arange(b[j]['W'].shape[1]) for j in range(len(perms), len(a) - 1)])
        Aa = forward(a, X)[i + 1]; Ab = forward(bb, X)[i + 1]
        Aa = (Aa - Aa.mean(0)) / (Aa.std(0) + 1e-6); Ab = (Ab - Ab.mean(0)) / (Ab.std(0) + 1e-6)
        _, c = linear_sum_assignment(-(Aa.T @ Ab)); perms.append(c)
    return permute(b, perms)
