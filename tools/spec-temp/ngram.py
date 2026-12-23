# Character n-gram LMs (interpolated Witten-Bell) for a speculative-decoding toy.
import glob, collections, numpy as np

def load_corpus():
    files = sorted(glob.glob('/mnt/project-files/docs/*.md') + [f for f in glob.glob('/mnt/project-files/docs/explorations/2026-*.md') if f.rsplit('/',1)[1] < '2026-12-23'])  # corpus frozen as of this run
    text = '\n'.join(open(f, encoding='utf-8').read() for f in files)
    cnt = collections.Counter(text)
    keep = sorted(c for c, n in cnt.items() if n >= 30)
    text = ''.join(c if c in keep else '?' for c in text)
    if '?' not in keep: keep = sorted(keep + ['?'])
    return text, keep

class NGram:
    def __init__(self, text, vocab, order):
        self.V = len(vocab); self.idx = {c: i for i, c in enumerate(vocab)}; self.order = order
        ids = [self.idx[c] for c in text]
        self.tables = []  # tables[k]: context tuple of length k -> Counter
        for k in range(order):
            t = collections.defaultdict(collections.Counter)
            for i in range(k, len(ids)):
                t[tuple(ids[i-k:i])][ids[i]] += 1
            self.tables.append(t)
        self.cache = {}
    def dist(self, ctx):
        ctx = tuple(ctx[-(self.order-1):]) if self.order > 1 else ()
        if ctx in self.cache: return self.cache[ctx]
        p = np.full(self.V, 1.0 / self.V)
        for k in range(0, self.order):
            if k > len(ctx): break
            h = ctx[len(ctx)-k:] if k else ()
            c = self.tables[k].get(h)
            if not c: break
            n = sum(c.values()); u = len(c)
            lam = n / (n + u)
            ml = np.zeros(self.V)
            for j, v in c.items(): ml[j] = v / n
            p = lam * ml + (1 - lam) * p
        self.cache[ctx] = p
        return p

def temper(p, T):
    if T == 0:
        q = np.zeros_like(p); q[np.argmax(p)] = 1.0; return q
    l = np.log(p) / T; l -= l.max(); e = np.exp(l); return e / e.sum()
