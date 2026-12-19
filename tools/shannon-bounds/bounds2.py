"""How tight are Shannon's (1951) guessing-game bounds?

Build an order-k character Markov source (27 symbols: a-z + space) from local
English text, sample a long sequence from it (so the true entropy rate is known),
then let guessers rank the next letter and compute Shannon's bounds from the
rank frequencies q_i:
  upper = -sum q_i log2 q_i
  lower = sum_i i (q_i - q_{i+1}) log2 i
Guessers: the ideal one (the source itself), lower-order models, and the ideal
one with Gumbel noise on its log-probs (an imperfect "human").
Usage: python3 -I bounds.py corpus.txt
"""
import sys, re, numpy as np
from collections import defaultdict

A = 27
rng = np.random.default_rng(0)
txt = open(sys.argv[1], encoding="utf-8", errors="ignore").read().lower()
txt = re.sub(r"[^a-z]+", " ", txt)
seq = np.array([26 if c == " " else ord(c) - 97 for c in txt], dtype=np.int64)

def fit(k, delta=0.01):
    """order-k model: dict context-tuple -> prob vector, with backoff to k-1."""
    counts = defaultdict(lambda: np.zeros(A))
    for t in range(k, len(seq)):
        counts[tuple(seq[t - k:t])][seq[t]] += 1
    return {c: (v + delta) / (v + delta).sum() for c, v in counts.items()}

models = {k: fit(k) for k in range(0, 7)}
uni = models[0][()]

def prob(k, ctx):
    while k > 0:
        p = models[k].get(tuple(ctx[-k:]))
        if p is not None:
            return p
        k -= 1
    return uni

def bounds(ranks):
    q = np.bincount(ranks, minlength=A + 1)[1:A + 1] / len(ranks)
    up = -(q[q > 0] * np.log2(q[q > 0])).sum()
    qn = np.append(q[1:], 0)
    i = np.arange(1, A + 1)
    lo = (i * (q - qn) * np.log2(i)).sum()
    return up, lo, q

def run(K, T=60000, guessers=(), tau=1.0):
    # sample from the order-K source, record true conditional entropy
    s = list(seq[:K])
    H = 0.0
    ranks = {g: [] for g in guessers}
    for t in range(T):
        p = prob(K, s)
        if tau != 1.0:
            p = p ** (1 / tau); p = p / p.sum()
        H += -(p * np.log2(p)).sum()
        x = rng.choice(A, p=p)
        for g in guessers:
            kind, arg = g
            if kind == "order":
                lp = np.log(prob(arg, s))
            else:  # noisy ideal: Gumbel(scale=arg) on log-probs
                lp = np.log(p) + arg * rng.gumbel(size=A)
            order = np.argsort(-lp, kind="stable")
            ranks[g].append(int(np.where(order == x)[0][0]) + 1)
        s.append(x)
    H /= T
    out = {}
    for g in guessers:
        up, lo, q = bounds(np.array(ranks[g]))
        out[g] = (up, lo, q[:3])
    return H, out

if __name__ == "__main__":
    K = 5
    for tau in [1.0, 0.8, 0.6, 0.45]:
        gs = [("order", K)] + [("order", j) for j in (3, 4)] + \
             [("noise", s) for s in (0.25, 0.5, 1.0)]
        H, out = run(K, guessers=gs, tau=tau)
        print(f"source order {K}, temperature {tau}: true entropy rate {H:.3f} bits/char")
        for g, (up, lo, q3) in out.items():
            name = "ideal" if g == ("order", K) else f"{g[0]}={g[1]}"
            flag = "  LOWER>TRUE" if lo > H else ""
            print(f"  {name:12s} upper {up:.3f}  lower {lo:.3f}  q1..3 {np.round(q3,3)}{flag}")
        sys.stdout.flush()
