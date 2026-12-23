# Separate the two ways temperature acts: the per-token distribution shape (T_eval) vs the text being generated (T_gen).
import sys, numpy as np
sys.path.insert(0, '/mnt/project-files/docs/explorations/tools/spec-temp')
from ngram import *
text, vocab = load_corpus(); cut = int(len(text) * 0.9); train, test = text[:cut], text[cut:]
d, t = int(sys.argv[1]), int(sys.argv[2])
D, Tm = NGram(train, vocab, d), NGram(train, vocab, t)
ids = [D.idx[c] for c in test]; V = len(vocab)
rng = np.random.default_rng(2)
starts = rng.choice(np.arange(20, len(ids) - 200), 300, replace=False); L = 120
gens = {'real text': [(list(ids[s-12:s+i])) for s in starts for i in range(0, L, 1)][:: 4]}
plain = {}
for Tg in [0, 0.5, 1.0, 2.0]:
    cs = []; outs = []
    for s in starts:
        ctx = list(ids[s-12:s])
        for i in range(L):
            if i % 4 == 0: cs.append(list(ctx))
            p = temper(Tm.dist(ctx), Tg); x = int(np.argmax(p)) if Tg == 0 else int(rng.choice(V, p=p)); ctx.append(x); outs.append(x)
    gens[f'target T={Tg}'] = cs; plain[Tg] = outs
Te = [0, 0.5, 1.0, 2.0]
print(f'draft {d}-gram, target {t}-gram: mean alpha = sum min(p_T, q_T); rows = where contexts come from, cols = T used for p,q')
print('contexts from      ' + '  '.join(f'Teval={x:<4}' for x in Te))
for name, cs in gens.items():
    P = [Tm.dist(c) for c in cs]; Q = [D.dist(c) for c in cs]
    row = [np.mean([np.minimum(temper(p, T), temper(q, T)).sum() for p, q in zip(P, Q)]) for T in Te]
    print(f'{name:18s} ' + '  '.join(f'{a:.3f}     ' for a in row))
# self-noise baseline for the losslessness check: two independent plain T=1 runs
o2 = []
for s in starts:
    ctx = list(ids[s-12:s])
    for i in range(L):
        p = temper(Tm.dist(ctx), 1.0); x = int(rng.choice(V, p=p)); ctx.append(x); o2.append(x)
a = np.bincount(plain[1.0], minlength=V) / len(o2); b = np.bincount(o2, minlength=V) / len(o2)
print(f'noise floor: unigram TV between two plain T=1 runs = {0.5*np.abs(a-b).sum():.4f}')
