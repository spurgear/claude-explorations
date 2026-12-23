# Speculative sampling (Leviathan/Chen) with char n-gram draft and target; gamma drafted tokens per target call.
# Measures tokens per target call vs the iid formula from mean alpha, and checks the output distribution.
import sys, numpy as np
sys.path.insert(0, '/mnt/project-files/docs/explorations/tools/spec-temp')
from ngram import *
text, vocab = load_corpus(); cut = int(len(text) * 0.9); train, test = text[:cut], text[cut:]
d, t, gamma = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
D, Tm = NGram(train, vocab, d), NGram(train, vocab, t)
ids = [D.idx[c] for c in test]
rng = np.random.default_rng(1)
starts = rng.choice(np.arange(20, len(ids) - 1), 300, replace=False)
L = 120
def run(T):
    calls = toks = 0; alphas_seq = []; out = []
    for s in starts:
        ctx = list(ids[s-12:s]); n = 0; aseq = []
        while n < L:
            # draft gamma tokens
            dc = list(ctx); qs = []; xs = []
            for _ in range(gamma):
                q = temper(D.dist(dc), T); x = int(np.argmax(q)) if T == 0 else int(rng.choice(len(q), p=q))
                qs.append(q); xs.append(x); dc.append(x)
            calls += 1; acc = 0
            for k in range(gamma):
                p = temper(Tm.dist(ctx + xs[:k]), T); q = qs[k]
                aseq.append(np.minimum(p, q).sum())
                if rng.random() < min(1.0, p[xs[k]] / q[xs[k]]): acc += 1; continue
                r = np.maximum(p - q, 0); r /= r.sum()
                y = int(np.argmax(r)) if T == 0 else int(rng.choice(len(r), p=r)); break
            else:
                p = temper(Tm.dist(ctx + xs), T); y = int(np.argmax(p)) if T == 0 else int(rng.choice(len(p), p=p))
            new = xs[:acc] + [y]; ctx += new; n += len(new); toks += len(new); out += new
        alphas_seq.append(np.array(aseq))
    a = np.concatenate(alphas_seq); m = a.mean()
    iid = (1 - m ** (gamma + 1)) / (1 - m)
    # lag-1 correlation of alpha within sequences
    x0 = np.concatenate([s[:-1] for s in alphas_seq]); x1 = np.concatenate([s[1:] for s in alphas_seq])
    rho = np.corrcoef(x0, x1)[0, 1] if a.std() > 0 else float('nan')
    return toks / calls, iid, m, rho, out
print(f'draft {d}-gram, target {t}-gram, gamma {gamma}, {len(starts)} prompts x {L} chars')
print(' T     tok/call  iid-pred  mean-alpha(gen ctx)  lag1-corr')
res = {}
for T in [0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
    tpc, iid, m, rho, out = run(T); res[T] = out
    print(f'{T:5.2f}  {tpc:.3f}    {iid:.3f}     {m:.3f}               {rho:.3f}')
# losslessness at T=1: compare char unigram of spec output vs plain target sampling from the same prompts
plain = []
for s in starts:
    ctx = list(ids[s-12:s])
    for _ in range(L):
        p = temper(Tm.dist(ctx), 1.0); x = int(rng.choice(len(p), p=p)); ctx.append(x); plain.append(x)
V = len(vocab); a = np.bincount(res[1.0], minlength=V) / len(res[1.0]); b = np.bincount(plain, minlength=V) / len(plain)
print(f'T=1 unigram TV(spec, plain target) = {0.5*np.abs(a-b).sum():.4f}  (n={len(res[1.0])}, {len(plain)})')
