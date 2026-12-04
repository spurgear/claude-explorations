# Real (toy) gradients: char-level MLP LM trained with Adam in numpy, then inspect grad of W1 (tall, 1024x256)
import sys, glob; sys.path.insert(0,'.')
import numpy as np
from pe import *
rng = np.random.default_rng(0)
txt = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob('/home/user/nanochat/**/*.py', recursive=True)))[:400000]
chars = sorted(set(txt)); stoi = {c:i for i,c in enumerate(chars)}; V=len(chars)
data = np.array([stoi[c] for c in txt]); C,E,H = 8,32,1024
P = {'emb':rng.standard_normal((V,E))*0.1, 'W1':rng.standard_normal((H,C*E))/np.sqrt(C*E), 'b1':np.zeros(H), 'W2':rng.standard_normal((V,H))/np.sqrt(H)}
M = {k:np.zeros_like(v) for k,v in P.items()}; S = {k:np.zeros_like(v) for k,v in P.items()}
def batch(B):
    ix = rng.integers(0,len(data)-C-1,B); X = np.stack([data[i:i+C] for i in ix]); Y = data[ix+C]; return X,Y
def fwdbwd(X,Y):
    B=len(Y); e = P['emb'][X].reshape(B,-1); h = e@P['W1'].T + P['b1']; a = np.maximum(h,0)
    lg = a@P['W2'].T; lg -= lg.max(1,keepdims=True); p = np.exp(lg); p/=p.sum(1,keepdims=True)
    loss = -np.log(p[np.arange(B),Y]).mean(); d = p; d[np.arange(B),Y]-=1; d/=B
    g = {'W2': d.T@a}; da = d@P['W2']; dh = da*(h>0); g['W1']=dh.T@e; g['b1']=dh.sum(0)
    de = (dh@P['W1']).reshape(B,C,E); ge = np.zeros_like(P['emb']); np.add.at(ge, X, de); g['emb']=ge
    return loss,g,(h>0).mean(0)
def sv(X): return np.linalg.svd(X.astype(np.float64), compute_uv=False)
mom = np.zeros_like(P['W1'])
for t in range(1,1501):
    X,Y = batch(128); loss,g,fire = fwdbwd(X,Y)
    mom = 0.95*mom + 0.05*g['W1']
    for k in P:
        M[k]=0.9*M[k]+0.1*g[k]; S[k]=0.999*S[k]+0.001*g[k]**2
        P[k]-= 3e-3*(M[k]/(1-0.9**t))/(np.sqrt(S[k]/(1-0.999**t))+1e-8)
    if t in (10,300,1500):
        for name,G in [('grad',g['W1']),('momentum',mom)]:
            s = sv(G); rel = s/np.linalg.norm(G); sr=(s**2).sum()/s[0]**2
            Xp = polar(G.astype(np.float32), PE, lowp=True); so = sv(Xp)
            rn = (Xp.astype(np.float64)**2).sum(1); alive = rn>1e-12
            Y2,_ = normuon(Xp,-1); sy = sv(Y2); k=int(0.9*len(sy))
            # correlation of per-neuron boost with firing rate
            boost = np.sqrt((Y2**2).sum(1)/np.maximum(rn,1e-30))
            cc = np.corrcoef(np.log(boost[alive]), fire[alive])[0,1] if alive.sum()>2 else np.nan
            print(f"step {t} loss {loss:.3f} {name:8s} stable_rank {sr:6.1f} frac>=5e-4 {np.mean(rel>=5e-4):.2f} | PE sv in[0.5,1.2] {np.mean((so>=0.5)&(so<=1.2)):.2f} | rows dead {np.mean(~alive):.2f} rownorm2 CV {rn[alive].std()/rn[alive].mean():.2f} | NorMuon sv max/p90 {sy[0]/sy[k]:.2f} | corr(log boost, fire rate) {cc:+.2f}")
