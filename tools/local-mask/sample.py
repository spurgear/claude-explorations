# Text statistics and samples: k-lookahead, SMC with local proposals, exact conditional (ban 'e', 120 characters, order 5).
import sys,numpy as np,time
from lm import *
rng=np.random.default_rng(0); t=corpus(); tr=t[:int(.9*len(t))]; lm=LM(tr,5); P=lm.P; T=120; m=lm.m; M=V**(m-1)
import collections; words=set(w for w,c in collections.Counter(re.split(r'[ .]+',tr)).items() if c>=2)
keep=np.ones(V); keep[IX['e']]=0; PA=P*keep
def look(h): return (PA.reshape(V,-1,V)*h.reshape(-1,V)).reshape(-1,V)
hs=[np.ones(lm.S)]
for i in range(T): hs.append(look(hs[-1]).sum(1))  # hs[r][s] = P(no banned letter in next r characters)
def step(s,h):
    nxt=(s%M)[:,None]*V+np.arange(V); W=PA[s]*h[nxt]; c=W.cumsum(1); z=c[:,-1]
    x=(rng.random(len(s))[:,None]*z[:,None]>c).sum(1).clip(0,V-1); return x,nxt[np.arange(len(s)),x],z
def run(R,N=1,k=None):   # k=None: exact; else lookahead k. N>1: SMC, resample when ESS<N/2, return one particle per run
    s=np.zeros(R*N,int); X=np.zeros((R*N,T),np.int8); lw=np.zeros((R,N)); 
    for i in range(T):
        rem=T-i-1; h=hs[rem] if k is None else hs[min(k,rem)]
        x,s,z=step(s,h); X[:,i]=x
        if N>1:
            lw+=np.log(z).reshape(R,N); w=np.exp(lw-lw.max(1,keepdims=True)); w/=w.sum(1,keepdims=True)
            bad=np.where((1/(w**2).sum(1)<N/2)|(i==T-1))[0]
            if len(bad):
                u=(rng.random((len(bad),1))+np.arange(N))/N; c=w[bad].cumsum(1); c[:,-1]=1+1e-9
                a=np.stack([np.searchsorted(c[j],u[j]) for j in range(len(bad))])+bad[:,None]*N
                src=np.arange(R*N).reshape(R,N); src[bad]=a; src=src.ravel(); X=X[src]; s=s[src]; lw[bad]=0
    if N>1: X=X[np.arange(R)*N+rng.integers(0,N,R)]
    return X
def report(name,X):
    s=np.zeros(len(X),int); lp=np.zeros(len(X)); ok=[]
    for i in range(T): x=X[:,i].astype(int); lp-=np.log(P[s,x]); s=(s%M)*V+x
    txt=[''.join(A[c] for c in r) for r in X]
    for q in txt: ws=[w for w in re.split(r'[ .]+',q)[1:-1] if w]; ok.append(np.mean([w in words for w in ws]) if ws else 0)
    print(f'{name:14s} cost {lp.mean()/T:.3f} nats/char, real words {np.mean(ok):.3f} (se {np.std(ok)/len(ok)**.5:.3f})',flush=True); return txt
save={}
save['exact']=report('exact',run(3000))
for k in (0,1,2,4,8): save[k]=report(f'lookahead {k}',run(3000,1,k))
for N,R in ((4,2000),(16,1000),(64,500),(256,150)): save[f'smc{N}']=report(f'SMC N={N}',run(R,N,0))
PA=P; hs=[np.ones(lm.S)]*(T+1); report('no ban',run(3000))
for k in (0,2,'exact'): print(k); [print('   ',q) for q in save[k][:4]]
