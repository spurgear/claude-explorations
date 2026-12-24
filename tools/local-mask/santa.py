# Secret Santa drawn name by name (put your own name back, redraw; if the last person is stuck, restart everyone)
# compared with a uniformly random valid draw (derangement). Exact DP + enumeration.
import math, itertools
from functools import lru_cache
def D(n):
    a,b=1,0
    for i in range(2,n+1): a,b=b,(i-1)*(a+b)
    return b if n>=1 else 1
def stats(n):
    # state: m names in the hat = m people still to draw; j of those people have their own name still in the hat.
    # current drawer is one of the j ("in") or m-j ("out"); by symmetry the order of draws is exchangeable, so
    # we carry (m, j) and pick the drawer uniformly among the remaining people.
    from collections import defaultdict
    # track total probability, and sum of prob*log(prob of this path)
    S={(n,n):(1.0,0.0)}; stuck=0.0
    for m in range(n,0,-1):
        T=defaultdict(lambda:[0.0,0.0])
        for (mm,j),(p,l) in S.items():
            for inn,pw in ((1,j/m),(0,(m-j)/m)):
                if pw==0: continue
                q=p*pw; ql=l*pw
                c=m-inn                      # allowed names
                if c==0: stuck+=q; continue
                step=-math.log(c)
                others=j-inn                 # allowed names whose owner has still to draw
                nout=c-others
                if others: 
                    r=others/c; t=T[(m-1,others-1)]; t[0]+=q*r; t[1]+=(ql+q*step)*r
                if nout:
                    r=nout/c; t=T[(m-1,others)]; t[0]+=q*r; t[1]+=(ql+q*step)*r
        S={k:tuple(v) for k,v in T.items()}
    ok=1-stuck
    Elog=sum(l for p,l in S.values())/ok - math.log(ok)
    return stuck, Elog+math.lgamma(n+1)+math.log(D(n)/math.factorial(n))
def enum(n):
    pr={}
    for s in itertools.permutations(range(n)):
        if any(s[i]==i for i in range(n)): continue
        w=1.0; left=set(range(n))
        for i in range(n):
            w/=len(left)-(i in left); left.discard(s[i])
        pr[s]=w
    Z=sum(pr.values()); N=len(pr); u=1/N
    kl=sum(p/Z*math.log(p/Z*N) for p in pr.values()); tv=.5*sum(abs(p/Z-u) for p in pr.values())
    r=[p/Z*N for p in pr.values()]
    M=[[sum(p for s,p in pr.items() if s[i]==j)/Z for j in range(n)] for i in range(n)]
    return 1-Z,kl,tv,min(r),max(r),M
if __name__=='__main__':
    print('enumeration: n stuck KL TV min/max of prob relative to fair')
    for n in range(3,10):
        s,kl,tv,a,b,M=enum(n); print(n,*(f'{x:.4f}' for x in (s,kl,tv,a,b)))
        if n in(4,6): 
            print(' gives-to table (row=drawer in order), fair =',round(1/(n-1),4)); [print('  ',[round(x,3) for x in r]) for r in M]
    print('DP: n stuck n*stuck KL')
    for n in (4,6,9,20,50,100,150): s,k=stats(n); print(n,f'{s:.5f} {n*s:.4f} {k:.5f}')
