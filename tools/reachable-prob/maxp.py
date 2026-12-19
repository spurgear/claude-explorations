# Max probability each token can reach when the context vector is pinned to a sphere of radius R
# (nanochat's final RMSNorm has no gain: ||h|| = sqrt(d)).  log p_i(h) is concave in h, so
# projected gradient ascent on the sphere finds the best direction per token.
import numpy as np
def lse(z):
    m = z.max(1, keepdims=True); return (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]
def max_reachable(W, R, steps=300, lr=0.5, softcap=None, b=None, idx=None):
    V, d = W.shape
    idx = np.arange(V) if idx is None else idx
    H = W[idx] / np.linalg.norm(W[idx], axis=1, keepdims=True) * R      # start along own row
    b = np.zeros(V) if b is None else b
    for t in range(steps):
        Z = H @ W.T + b
        if softcap: Zc = softcap * np.tanh(Z / softcap); dZ = 1 - np.tanh(Z / softcap) ** 2
        else: Zc, dZ = Z, 1.0
        P = np.exp(Zc - Zc.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        G = -P; G[np.arange(len(idx)), idx] += 1                         # d logp_i / d logits
        G = (G * dZ) @ W
        G -= (G * H).sum(1, keepdims=True) * H / R**2                    # tangent part
        H = H + lr * G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12) * R * 0.1 * (1 - t / steps)
        H = H / np.linalg.norm(H, axis=1, keepdims=True) * R
    Z = H @ W.T + b
    if softcap: Z = softcap * np.tanh(Z / softcap)
    return np.exp(Z[np.arange(len(idx)), idx] - lse(Z))
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    V = 4096
    for d in (32, 64, 128):
        for s in (0.05, 0.1, 0.2, 0.4):         
            W = rng.normal(0, s, (V, d))          # per-coord std s -> |w| ~ s*sqrt(d); logit along own row = s*d
            p = max_reachable(W, np.sqrt(d))
            naive = np.exp(s*d) / (np.exp(s*d) + V - 1)
            print(f"d={d:4d} s={s:.2f} |w|={s*np.sqrt(d):.2f} own-logit≈{s*d:5.1f} log V={np.log(V):.1f}  "
                  f"maxp median {np.median(p):.3f} min {p.min():.3f} max {p.max():.3f}   naive e^(sd)/(e^(sd)+V) {naive:.3f}")
