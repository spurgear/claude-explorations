# Tiny from-scratch transformer learning a+b=c under three digit tokenizations.
# Crossed version: input operands chunked by ISCHEME, answer chunked by OSCHEME (2026-12-21 am).
# usage: python3 tok_cross.py ISCHEME OSCHEME SEED STEPS OUT.jsonl   (schemes in d1, l2r2, r2l2)
import sys, json, time, math
import numpy as np, jax, jax.numpy as jnp, optax

ISCHEME, OSCHEME, SEED, STEPS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
SCHEME = ISCHEME + ">" + OSCHEME
MAXLEN = 6                      # operand digits 1..6, answer up to 7

# vocab: 1-digit chunks 0-9, 2-digit 10..109, 3-digit 110..1109
def chunk_id(s):
    return int(s) if len(s) == 1 else 10 + int(s)
PLUS, EQ, EOS, PAD = 110, 111, 112, 113
V = 114

def tok(n, sch):
    K = {"d1": 1, "l2r2": 2, "r2l2": 2}[sch]; R2L = sch.startswith("r2l")
    s = str(n)
    if K == 1: return [int(c) for c in s]
    if R2L:
        r = len(s) % K
        parts = ([s[:r]] if r else []) + [s[i:i+K] for i in range(r, len(s), K)]
    else:
        parts = [s[i:i+K] for i in range(0, len(s), K)]
    return [chunk_id(p) for p in parts]

def rand_num(rng, L):
    if L == 1: return int(rng.integers(0, 10))
    return int(rng.integers(10**(L-1), 10**L))

import os
LENS = [int(x) for x in os.environ.get("LENS", "1,2,3,4,5,6").split(",")]   # operand lengths used in TRAINING only
def example(rng):
    la, lb = rng.integers(1, MAXLEN+1, size=2) if len(LENS) == MAXLEN else rng.choice(LENS, size=2)
    a, b = rand_num(rng, la), rand_num(rng, lb)
    return a, b

SEQ = 2*MAXLEN + 2 + (MAXLEN+1) + 1  # generous upper bound in tokens
def encode(a, b):
    p = tok(a, ISCHEME) + [PLUS] + tok(b, ISCHEME) + [EQ]
    ans = tok(a+b, OSCHEME) + [EOS]
    x = p + ans
    return x, len(p), len(ans)

def batch(rng, n):
    X = np.full((n, SEQ), PAD, np.int32); M = np.zeros((n, SEQ), np.float32)
    for i in range(n):
        a, b = example(rng)
        x, lp, la = encode(a, b)
        X[i, :len(x)] = x
        M[i, lp-1:lp-1+la] = 1.0   # positions whose NEXT token is an answer token
    return X, M

D, H, NL = 128, 4, 3
def init(key):
    ks = jax.random.split(key, 2 + 4*NL)
    p = {"emb": jax.random.normal(ks[0], (V, D)) * 0.02, "out": jax.random.normal(ks[1], (D, V)) * 0.02, "layers": []}
    for l in range(NL):
        k = ks[2+4*l:6+4*l]
        p["layers"].append({"qkv": jax.random.normal(k[0], (D, 3*D)) / math.sqrt(D),
                            "o": jax.random.normal(k[1], (D, D)) / math.sqrt(D) * 0.5,
                            "fc": jax.random.normal(k[2], (D, 4*D)) / math.sqrt(D),
                            "proj": jax.random.normal(k[3], (4*D, D)) / math.sqrt(4*D) * 0.5})
    return p

def rms(x): return x * jax.lax.rsqrt(jnp.mean(x*x, -1, keepdims=True) + 1e-6)
hd = D // H
freqs = 1.0 / (10000 ** (np.arange(0, hd, 2) / hd))
ang = np.arange(SEQ)[:, None] * freqs[None]
COS, SIN = jnp.array(np.cos(ang)), jnp.array(np.sin(ang))
def rope(x):  # x: B,T,H,hd
    x1, x2 = x[..., :hd//2], x[..., hd//2:]
    c, s = COS[None, :x.shape[1], None], SIN[None, :x.shape[1], None]
    return jnp.concatenate([x1*c - x2*s, x1*s + x2*c], -1)

def forward(p, X):
    B, T = X.shape
    h = jax.nn.one_hot(X, V) @ p["emb"]
    mask = jnp.tril(jnp.ones((T, T), bool))
    for L in p["layers"]:
        q, k, v = jnp.split(rms(h) @ L["qkv"], 3, -1)
        q, k, v = [t.reshape(B, T, H, hd) for t in (q, k, v)]
        q, k = rope(q), rope(k)
        q, k, v = [t.transpose(0, 2, 1, 3) for t in (q, k, v)]
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(hd)
        att = jax.nn.softmax(jnp.where(mask, att, -1e9), -1)
        h = h + (att @ v).transpose(0, 2, 1, 3).reshape(B, T, D) @ L["o"]
        h = h + jax.nn.relu(rms(h) @ L["fc"]) @ L["proj"]
    return rms(h) @ p["out"]

def loss_fn(p, X, M):
    lg = forward(p, X[:, :-1])
    lp = jax.nn.log_softmax(lg)
    nll = -(lp * jax.nn.one_hot(X[:, 1:], V)).sum(-1)
    m = M[:, :-1]
    return (nll * m).sum() / m.sum()

sched = optax.warmup_cosine_decay_schedule(0, 2e-3, 300, STEPS, 2e-5)
opt = optax.adamw(sched, b1=0.9, b2=0.98, weight_decay=0.1)
@jax.jit
def step(p, s, X, M):
    l, g = jax.value_and_grad(loss_fn)(p, X, M)
    g, _ = optax.clip_by_global_norm(1.0).update(g, None)
    u, s = opt.update(g, s, p)
    return optax.apply_updates(p, u), s, l

# fixed test set, stratified over all 36 (la, lb) length pairs
trng = np.random.default_rng(12345)
test = []
for la in range(1, MAXLEN+1):
    for lb in range(1, MAXLEN+1):
        for _ in range(60):
            test.append((rand_num(trng, la), rand_num(trng, lb)))
TP = [tok(a, ISCHEME) + [PLUS] + tok(b, ISCHEME) + [EQ] for a, b in test]
TA = [tok(a+b, OSCHEME) + [EOS] for a, b in test]

@jax.jit
def next_tok(p, X, pos):
    lg = forward(p, X)
    return jnp.argmax(jnp.take_along_axis(lg, pos[:, None, None], 1)[:, 0], -1)

def evaluate(p):
    n = len(test); X = np.full((n, SEQ), PAD, np.int32); pos = np.array([len(t)-1 for t in TP])
    for i, t in enumerate(TP): X[i, :len(t)] = t
    outs = [[] for _ in range(n)]
    for j in range(MAXLEN+2):
        nt = np.array(next_tok(p, jnp.array(X), jnp.array(pos)))
        for i in range(n):
            if pos[i]+1 < SEQ:
                X[i, pos[i]+1] = nt[i]; outs[i].append(int(nt[i]))
        pos = np.minimum(pos+1, SEQ-2)
    rec = []
    for i, (a, b) in enumerate(test):
        o = outs[i][:len(TA[i])]
        rec.append(dict(a=a, b=b, ok=int(o == TA[i]), first_ok=int(o[:1] == TA[i][:1])))
    return rec

rng = np.random.default_rng(SEED)
p = init(jax.random.PRNGKey(SEED)); s = opt.init(p)
t0 = time.time(); f = open(OUT, "w")
for it in range(1, STEPS+1):
    X, M = batch(rng, 128)
    p, s, l = step(p, s, jnp.array(X), jnp.array(M))
    if it % (STEPS // 6) == 0 or it == 200:
        rec = evaluate(p)
        acc = np.mean([r["ok"] for r in rec])
        f.write(json.dumps(dict(scheme=SCHEME, seed=SEED, step=it, loss=float(l), acc=float(acc), t=time.time()-t0,
                                rec=rec if it == STEPS else None)) + "\n"); f.flush()
        print(SCHEME, SEED, it, round(float(l), 4), round(float(acc), 3), round(time.time()-t0), flush=True)
