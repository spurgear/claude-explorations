# Is greedy text's high acceptance from repetition loops? Split greedy-context positions by whether the
# last 16 chars already occurred earlier in the same generated stretch.
import sys, numpy as np
sys.path.insert(0, '/mnt/project-files/docs/explorations/tools/spec-temp')
from ngram import *
text, vocab = load_corpus(); cut = int(len(text) * 0.9); train, test = text[:cut], text[cut:]
d, t = int(sys.argv[1]), int(sys.argv[2])
D, Tm = NGram(train, vocab, d), NGram(train, vocab, t)
ids = [D.idx[c] for c in test]; V = len(vocab)
rng = np.random.default_rng(2)
starts = rng.choice(np.arange(20, len(ids) - 200), 300, replace=False); L = 120
inl, outl = [], []
for s in starts:
    ctx = list(ids[s-12:s]); gen = []
    for i in range(L):
        p, q = Tm.dist(ctx), D.dist(ctx)
        a = float(np.argmax(p) == np.argmax(q))
        g = tuple(gen[-16:]); s_ = ''.join(map(chr, gen))
        looped = len(gen) >= 32 and any(tuple(gen[j:j+16]) == g for j in range(len(gen) - 16 - 1))
        (inl if looped else outl).append(a)
        x = int(np.argmax(p)); ctx.append(x); gen.append(x)
print(f'draft {d}, target {t}, greedy: {len(inl)/(len(inl)+len(outl)):.2f} of positions inside a repeat loop; '
      f'top-1 agreement in loops {np.mean(inl):.3f}, outside {np.mean(outl):.3f}')
