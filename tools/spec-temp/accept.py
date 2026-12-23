# Per-position acceptance alpha = sum min(p_T, q_T) on held-out text contexts, vs temperature.
import sys, numpy as np
sys.path.insert(0, '/mnt/project-files/docs/explorations/tools/spec-temp')
from ngram import *
text, vocab = load_corpus()
cut = int(len(text) * 0.9); train, test = text[:cut], text[cut:]
pairs = [(int(a), int(b)) for a, b in (s.split(',') for s in sys.argv[1:])] or [(3, 7)]
rng = np.random.default_rng(0)
pos = rng.choice(np.arange(10, len(test)), 3000, replace=False)
Ts = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0]
models = {}
for d, t in pairs:
    for o in (d, t):
        if o not in models: models[o] = NGram(train, vocab, o)
    D, Tm = models[d], models[t]
    ids = [D.idx[c] for c in test]
    P = np.array([Tm.dist(ids[:i][-10:]) for i in pos]); Q = np.array([D.dist(ids[:i][-10:]) for i in pos])
    agree = P.argmax(1) == Q.argmax(1)
    print(f'draft {d}-gram, target {t}-gram: top-1 agree {agree.mean():.3f}, V={len(vocab)}')
    print(' T      alpha   alpha|agree  alpha|disagree  H_target(bits)')
    for T in Ts:
        Pt = np.array([temper(p, T) for p in P]); Qt = np.array([temper(q, T) for q in Q])
        a = np.minimum(Pt, Qt).sum(1)
        H = -(Pt * np.log2(np.clip(Pt, 1e-300, 1))).sum(1).mean()
        print(f'{T:6.2f}  {a.mean():.3f}   {a[agree].mean():.3f}        {a[~agree].mean():.3f}          {H:.2f}')
    # high-T prediction: alpha ~ 1 - c/T, c = (1/2V) sum |r - mean r| per position, r = log p - log q
    r = np.log(P) - np.log(Q); c = (np.abs(r - r.mean(1, keepdims=True)).sum(1) / (2 * len(vocab))).mean()
    print(f' high-T slope c = {c:.3f}  -> predicted alpha(10) {1-c/10:.3f}, alpha(100) {1-c/100:.4f}')
