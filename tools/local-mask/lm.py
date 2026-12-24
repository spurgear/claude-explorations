# Exact comparison of local masking vs the true conditional distribution for a character n-gram LM.
# Corpus: tiny Shakespeare, lower-cased, 28 symbols (space/newline -> space, a-z, one symbol for punctuation).
import numpy as np, re
A=' abcdefghijklmnopqrstuvwxyz.'; V=len(A); IX={c:i for i,c in enumerate(A)}
def corpus(path='/home/user/shake.txt'):
    t=open(path).read().lower().replace("'",'')
    t=re.sub(r'[^a-z\s]+','.',t); t=re.sub(r'\s+',' ',t)
    return t
class LM:
    """interpolated Witten-Bell n-gram, stored densely: P[ctx, c] with ctx = last m = order-1 characters"""
    def __init__(s,text,order):
        x=np.array([IX[c] for c in text]); s.m=m=order-1; s.S=V**m
        P=np.full((1,V),1/V)
        for k in range(order):
            code=np.zeros(len(x)-k,dtype=np.int64)
            for j in range(k): code=code*V+x[j:len(x)-k+j]
            C=np.bincount(code*V+x[k:],minlength=V**(k+1)).reshape(-1,V).astype(np.float64)
            n=C.sum(1,keepdims=True); u=(C>0).sum(1,keepdims=True)
            low=np.tile(P,(V if k else 1,1))              # drop the oldest character
            P=(C+u*low)/np.maximum(n+u,1); P=np.where(n>0,P,low)
        s.P=P
    def next(s,h):  # h over contexts -> matrix [ctx,c] of h(next ctx)
        return np.tile(h.reshape(-1,V),(V,1)) if s.m>0 else np.full((1,V),h[0])
    def push(s,mu,W):  # distribution over contexts, one step under policy W
        F=mu[:,None]*W
        return F.reshape(V,-1,V).sum(0).reshape(-1)
def xlogx(p,q): 
    with np.errstate(divide='ignore',invalid='ignore'): return np.where(p>0,p*np.log(p/q),0.)
