# Toy: a cross-entropy-trained softmax "base model" is calibrated; REINFORCE with a
# 0/1 correctness reward (mean baseline, as in nanochat chat_rl.py) with optional KL
# to the base. Track test accuracy, mean top confidence, ECE, AUROC of confidence.
import numpy as np, sys, json
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
d, K = 16, 6
Wt = rng.normal(size=(d, K))
def sample_x(n):
    x = rng.normal(size=(n, d))
    s = rng.uniform(0.05, 1.2, size=(n, 1))   # per-question "difficulty": temperature of truth
    return x, s
def ptrue(x, s):
    z = (x @ Wt) * s; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def feats(x, s):  # model sees x and the scale (so it *can* know its uncertainty), quadratic-ish features
    return np.concatenate([x * s, x, s, np.ones_like(s)], 1)
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def sample_cat(p):
    u = rng.random((p.shape[0], 1)); return (p.cumsum(1) < u).sum(1).clip(0, p.shape[1]-1)
# ---- base: CE training on sampled labels
import os
Ntr = int(os.environ.get("NTR", 40000))
xtr, str_ = sample_x(Ntr); Ftr = feats(xtr, str_); ytr = sample_cat(ptrue(xtr, str_))
D = Ftr.shape[1]; W = np.zeros((D, K))
m = np.zeros_like(W); v = np.zeros_like(W)
for t in range(1, int(os.environ.get("BASE_STEPS", 3000))+1):
    idx = rng.integers(0, Ntr, 2048); P = softmax(Ftr[idx] @ W); P[np.arange(len(idx)), ytr[idx]] -= 1
    g = Ftr[idx].T @ P / len(idx)
    m = .9*m + .1*g; v = .999*v + .001*g*g; W -= 1e-2 * (m/(1-.9**t)) / (np.sqrt(v/(1-.999**t)) + 1e-8)
W0 = W.copy()
xte, ste = sample_x(20000); Fte = feats(xte, ste); Pte = ptrue(xte, ste)
def evaluate(W):
    P = softmax(Fte @ W); top = P.argmax(1); conf = P.max(1)
    corr = Pte[np.arange(len(top)), top]        # expected correctness of top answer (noise-free)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(conf[bins==b].mean() - corr[bins==b].mean()) * (bins==b).mean() for b in range(15) if (bins==b).any())
    # AUROC of conf for correctness, using expected correctness as soft labels
    o = np.argsort(conf); c = corr[o]; n = len(c); ranks = np.arange(1, n+1)
    pos = c.sum(); auroc = ((c * ranks).sum() - pos*(pos+1)/2 * 0 - (c*ranks).sum()*0 + 0)  # placeholder
    # soft AUROC: P(conf_i > conf_j) weighted by c_i (1-c_j)
    cum_neg = np.cumsum(1 - c) - (1 - c)
    auroc = (c * cum_neg).sum() / (pos * (n - pos))
    ent = -(P * np.log(P + 1e-12)).sum(1).mean()
    return dict(acc=corr.mean(), conf=conf.mean(), ece=ece, auroc=auroc, ent=ent)
def run_rl(beta, steps=4000, lr=3e-3, G=8, B=256, log_every=500):
    W = W0.copy(); m = np.zeros_like(W); v = np.zeros_like(W); out = []
    for t in range(1, steps+1):
        x, s = sample_x(B); F = feats(x, s); pt = ptrue(x, s)
        P = softmax(F @ W); P0 = softmax(F @ W0)
        g = np.zeros_like(W)
        for _ in range(G):
            a = sample_cat(P); y = sample_cat(pt); r = (a == y).astype(float)
            # reward incl. KL penalty per sample (k1 estimator, as in sequence-level RLHF)
            r = r - beta * (np.log(P[np.arange(B), a]) - np.log(P0[np.arange(B), a]))
            g += r[:, None, None].squeeze(-1)[:, None] * 0 if False else 0
            yield_adv = r
            if _ == 0: R = np.zeros((G, B)); A = np.zeros((G, B), int)
            R[_] = r; A[_] = a
        adv = R - R.mean(0, keepdims=True)    # group mean baseline per question
        for gi in range(G):
            onehot = np.zeros_like(P); onehot[np.arange(B), A[gi]] = 1
            g -= F.T @ ((onehot - P) * adv[gi][:, None]) / (B * G)   # minus: we descend on -J
        m = .9*m + .1*g; v = .999*v + .001*g*g; W -= lr * (m/(1-.9**t)) / (np.sqrt(v/(1-.999**t)) + 1e-8)
        if t % log_every == 0: out.append(dict(step=t, **evaluate(W)))
    return W, out
if __name__ == "__main__":
    res = {"base": evaluate(W0)}
    for beta in [0.0, 0.05, 0.1, 0.3]:
        W, out = run_rl(beta)
        res[f"beta={beta}"] = out
    print(json.dumps(res, indent=1, default=float))
