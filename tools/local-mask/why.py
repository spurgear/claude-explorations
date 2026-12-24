# (a) What predicts a letter's distortion: its frequency, or how much the current character decides whether it comes next?
# (b) Where the e-ban distortion sits (order 5). usage: why.py a|b
import sys,numpy as np
from lm import *
t=corpus(); tr=t[:int(.9*len(t))]
def pol(PA,h):
    W=(PA.reshape(V,-1,V)*h.reshape(-1,V)).reshape(-1,V); z=W.sum(1); return W/np.maximum(z,1e-300)[:,None],z
def stat(lm,W,mu,n=80):
    for _ in range(n):
        new=lm.push(mu,W); d=abs(new-mu).sum(); mu=new
        if d<1e-6: break
    return mu
if sys.argv[1]=='a':
    lm=LM(tr,4); P=lm.P; b=np.zeros(lm.S); b[0]=1; mu=stat(lm,P,b)
    kl={r.split()[0]:float(r.split('0: ')[1].split()[0]) for r in open('rate_order4.txt') if not r.startswith('#')}
    rows=[]
    for L in A[1:27]:
        q=P[:,IX[L]]; nxt=np.broadcast_to(q.reshape(-1,1,V)[:,0,:],(q.size//V,V))   # q(next ctx) by (last m-1 chars, new char)
        Q=np.tile(nxt,(V,1)).reshape(-1,V)                                          # [ctx,c] -> P(L | ctx shifted by c)
        qb=(P*Q).sum(1,keepdims=True); I=(mu[:,None]*P*(xlogx(Q,qb)+xlogx(1-Q,1-qb))).sum()
        rows.append((L,(mu*q).sum(),I,kl[L]))
    f,I,k=(np.array([r[i] for r in rows]) for i in (1,2,3))
    rk=lambda x:np.argsort(np.argsort(x)); ok=k>1e-4
    print('letters used',ok.sum(),'log-log corr of distortion with frequency %.3f, with foreshadowing %.3f'%tuple(np.corrcoef(np.log(x[ok]),np.log(k[ok]))[0,1] for x in(f,I)))
    print('rank corr %.3f %.3f'%tuple(np.corrcoef(rk(x),rk(k))[0,1] for x in(f,I)))
    for r in sorted(rows,key=lambda r:-r[3])[:12]: print(r[0],'freq %.4f foreshadow %.5f KL %.5f KL/freq %.2f'%(*r[1:],r[3]/r[1]))
else:
    lm=LM(tr,5); P=lm.P; keep=np.ones(V); keep[IX['e']]=0; PA=P*keep; h=np.ones(lm.S)
    for _ in range(20): h=pol(PA,h)[1]
    G,_=pol(PA,h); W,Z=pol(PA,np.ones(lm.S)); b=np.zeros(lm.S); b[0]=1; mg=stat(lm,G,b); ml=stat(lm,W,mg)
    dec=lambda s:''.join(A[s//V**i%V] for i in range(3,-1,-1))
    d=ml*xlogx(W,G).sum(1); top=np.argsort(-d)[:12]
    print('total',d.sum(),'share in top 100 contexts',np.sort(d)[-100:].sum()/d.sum())
    # group by the current word fragment
    from collections import defaultdict
    fr=defaultdict(float)
    for s in np.nonzero(d!=0)[0]: fr[re.split(r'[ .]',dec(s))[-1]]+=d[s]
    bylen=defaultdict(float)
    for w,v in fr.items(): bylen[len(w)]+=v
    print('share of distortion by letters already written in the current word (4 = 4 or more)',{k:round(v/d.sum(),3) for k,v in sorted(bylen.items())})
    print('top fragments',[(w,round(v/d.sum(),3)) for w,v in sorted(fr.items(),key=lambda x:-x[1])[:12]])
    end=np.array([re.split(r'[ .]',dec(s))[-1] for s in range(lm.S)])
    for w in ['t','th','h','w','b','s','m']:
        a=(ml[end==w].sum()/ml[end==''].sum(), mg[end==w].sum()/mg[end==''].sum()); print('P(word starts with',w+')','local %.3f exact %.3f'%a)
    m=end=='th'; print('after th: allowed mass under local',(ml[m]*Z[m]).sum()/ml[m].sum())
    for nm,M,mu in (('local',W,ml),('exact',G,mg)): 
        r=(mu[m,None]*M[m]).sum(0)/mu[m].sum(); print(nm,'next after th:',[(A[i],round(r[i],3)) for i in np.argsort(-r)[:5]])
