# KL per character between k-character-lookahead masking and the exact conditional, for a banned letter.
# usage: rate.py ORDER LETTERS [k list]
import sys,numpy as np
from lm import *
order=int(sys.argv[1]); letters=sys.argv[2]; Ks=[int(k) for k in sys.argv[3].split(',')] if len(sys.argv)>3 else [0]
t=corpus(); lm=LM(t[:int(.9*len(t))],order); P=lm.P
def policy(PA,h):
    W=(PA.reshape(V,-1,V)*h.reshape(-1,V)).reshape(-1,V); z=W.sum(1); W/=np.maximum(z,1e-300)[:,None]; return W,z
def stationary(W,mu,nmax=80):
    for _ in range(nmax):
        new=lm.push(mu,W); d=np.abs(new-mu).sum(); mu=new
        if d<1e-6: break
    return mu
base=np.zeros(lm.S); base[0]=1; mu0=stationary(P,base); freq=(mu0[:,None]*P).sum(0)
print(f'# order {order}: letter, share of text, survival/char, -log | k: KL(k||exact) KL(exact||k), nats/char',flush=True)
for L in letters:
    keep=np.ones(V); keep[IX[L]]=0; PA=P*keep; h=np.ones(lm.S); hs=[h]; old=0
    for i in range(40):
        h=policy(PA,h)[1]; r=h.max(); r2=(h@mu0)/(hs[-1]@mu0); hs.append(h)
        if i>max(Ks) and abs(r2-old)<1e-8: break
        old=r2
    G,_=policy(PA,h); muG=stationary(G,base); out=[]
    for k in Ks:
        W,_=policy(PA,hs[k]); mu=stationary(W,muG)
        out.append((k,(mu[:,None]*xlogx(W,G)).sum(),(muG[:,None]*xlogx(G,W)).sum()))
    print(L,f'{freq[IX[L]]:.4f} {r2:.4f} {-np.log(r2):.4f} |',' '.join(f'{k}: {a:.5f} {b:.5f}' for k,a,b in out),flush=True)
