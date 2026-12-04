import numpy as np
PE = [(8.156554524902461,-22.48329292557795,15.878769915207462),
      (4.042929935166739,-2.808917465908714,0.5000178451051316),
      (3.8916678022926607,-2.772484153217685,0.5060648178503393),
      (3.285753657755655,-2.3681294933425376,0.46449024233003106),
      (2.3465413258596377,-1.7097828382687081,0.42323551169305323)]
KJ = [(3.4445,-4.7750,2.0315)]*5
def scalar(x, coeffs):
    for a,b,c in coeffs: x = a*x + b*x**3 + c*x**5
    return x
def bf16(x):
    x = np.asarray(x, np.float32); u = x.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)
def polar(G, coeffs, lowp=False):
    r = (lambda z: bf16(z)) if lowp else (lambda z: z)
    X = G / (np.linalg.norm(G) * 1.01 + 1e-6); X = r(X)
    tall = X.shape[0] > X.shape[1]
    for a,b,c in coeffs:
        if tall:
            A = r(X.T @ X); B = r(b*A + c*r(A@A)); X = r(a*X + r(X@B))
        else:
            A = r(X @ X.T); B = r(b*A + c*r(A@A)); X = r(a*X + r(B@X))
    return X
def normuon(g, red_dim, buf=None, beta2=0.9):
    v_mean = (g.astype(np.float64)**2).mean(axis=red_dim, keepdims=True)
    n = g.shape[red_dim]
    v_norm = np.sqrt(v_mean.sum()*n)
    buf = v_mean*(1-beta2) if buf is None else buf*beta2 + v_mean*(1-beta2)
    step = 1/np.sqrt(np.maximum(buf,1e-10))
    v_norm_new = np.sqrt(((v_mean*n)*step**2).sum())
    return g*step*(v_norm/v_norm_new), buf
