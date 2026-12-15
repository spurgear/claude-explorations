# Rare-token input embeddings under different optimizers.
# Token x ~ Zipf(1.1) over V; label y = c(x) with prob q, else uniform over C.
# Model: logits = rmsnorm(E[x]) @ W  (like nanochat: embedding -> norm). E is trained by the
# optimizer under test; W always by Adam(0.9,0.999). Metric: excess CE vs the true label distribution,
# per token, grouped by expected number of occurrences over training.
import numpy as np, sys, json
V,d,C,B,T,q = 16384,32,32,64,20000,0.6
def make(seed):
    r=np.random.default_rng(seed)
    p=1/np.arange(1,V+1)**1.1; p/=p.sum()
    return r,p,r.integers(0,C,V)
def rms(e): return np.sqrt((e*e).mean(-1,keepdims=True)+1e-12)
def excess(E,W,c):
    h=E/rms(E); z=h@W; z-=z.max(1,keepdims=True); logp=z-np.log(np.exp(z).sum(1,keepdims=True))
    true=np.full((V,C),(1-q)/C); true[np.arange(V),c]+=q
    H=-(true*np.log(true)).sum(1)
    return -(true*logp).sum(1)-H
def train(opt,lr,seed=0,b1=0.8,b2=0.995,eps=1e-10,init=0.8,track=None):
    r,p,c=make(seed)
    E=r.normal(0,init,(V,d)); W=r.normal(0,0.02,(d,C))
    mE=np.zeros_like(E); vE=np.zeros_like(E); nrow=np.zeros(V)   # nrow: per-row step count (lazy)
    mW=np.zeros_like(W); vW=np.zeros_like(W)
    hist=[]
    for t in range(1,T+1):
        f=1.0 if t<T//2 else 2*(1-t/T)+1e-3        # constant then linear decay (like a warmdown)
        x=r.choice(V,B,p=p); noisy=r.random(B)>q
        y=np.where(noisy,r.integers(0,C,B),c[x])
        e=E[x]; s=rms(e); h=e/s; z=h@W; z-=z.max(1,keepdims=True); P=np.exp(z); P/=P.sum(1,keepdims=True)
        P[np.arange(B),y]-=1; P/=B
        gW=h.T@P; gh=P@W.T
        ge=(gh-h*(gh*h).mean(1,keepdims=True))/s
        gE=np.zeros_like(E); np.add.at(gE,x,ge)
        # head: Adam 0.9/0.999 lr 3e-3
        mW=0.9*mW+0.1*gW; vW=0.999*vW+0.001*gW*gW
        W-=3e-3*f*(mW/(1-0.9**t))/(np.sqrt(vW/(1-0.999**t))+1e-10)
        if opt=='sgd':
            E-=lr*f*gE
        elif opt=='adam':
            mE=b1*mE+(1-b1)*gE; vE=b2*vE+(1-b2)*gE*gE
            E-=lr*f*(mE/(1-b1**t))/(np.sqrt(vE/(1-b2**t))+eps)
        elif opt=='coupled':   # Coupled Adam: second moment averaged over the vocabulary, per coordinate
            mE=b1*mE+(1-b1)*gE; vE=b2*vE+(1-b2)*gE*gE
            vbar=vE.mean(0,keepdims=True)
            E-=lr*f*(mE/(1-b1**t))/(np.sqrt(vbar/(1-b2**t))+eps)
        elif opt=='lazy':      # SparseAdam-style: moments and step count only advance for rows present
            u=np.unique(x); nrow[u]+=1; n=nrow[u][:,None]
            mE[u]=b1*mE[u]+(1-b1)*gE[u]; vE[u]=b2*vE[u]+(1-b2)*gE[u]**2
            E[u]-=lr*f*(mE[u]/(1-b1**n))/(np.sqrt(vE[u]/(1-b2**n))+eps)
        if track is not None and t%2000==0: hist.append(float(np.mean(np.linalg.norm(E,axis=1))))
    ex=excess(E,W,c); cnt=p*B*T
    return ex,cnt,E
def buckets(ex,cnt):
    edges=[(1e3,1e9),(100,1e3),(30,100),(10,30),(3,10),(0,3)]
    return [float(ex[(cnt>=a)&(cnt<b)].mean()) for a,b in edges]
if __name__=="__main__":
    opt=sys.argv[1]; lr=float(sys.argv[2]); kw=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
    ex,cnt,E=train(opt,lr,**kw)
    print(json.dumps(dict(opt=opt,lr=lr,kw=kw,buckets=[round(b,3) for b in buckets(ex,cnt)],mean_weighted=round(float((ex*cnt).sum()/cnt.sum()),4),mean_tokens=round(float(ex.mean()),3))))
