"""Private noise only during the first 300 steps, none afterwards. Do the arms then drift
together or apart, under swinging vs constant supply? Disagreement = mean pairwise
mismatched cells / mean arm size, among all ice so far;
then the same for only the ice frozen within each time window."""
import sys,json
from arms import *
job=int(sys.argv[1]); G0=np.sqrt(2e-4*8e-3)
J=[('swing',a,h) for a in (6.3,20) for h in range(10)]+[('const',float(c),m) for c in np.geomspace(1,3.33,10) for m in range(2)]
for k,a,h in J[job::4]:
    g=G0*(a**np.random.default_rng(h).uniform(-1,1,60) if k=='swing' else np.full(60,a))
    n=grow(R,BETA,1.0,g,SEG,0.,0,STOP)[1]
    T=arms(grow(R,BETA,1.0,np.repeat(g,SEG)[:n],1,1.,70+h,R-2,0,300)[0])
    o=[]
    for t in (300,450,600,800,1000,1200,n):
        A=(T>=0)&(T<=t); o.append(float(np.mean([(A[i]^A[j]).sum() for i in range(6) for j in range(i)])/max(A.sum(1).mean(),1)))
    b=(300,600,900,1200,n); w=[]
    for lo,hi in zip(b,b[1:]):
        A=(T>lo)&(T<=hi); w.append(float(np.mean([(A[i]^A[j]).sum() for i in range(6) for j in range(i)])/A.sum(1).mean()))
    print(json.dumps([k,a,h,n,float(g[:n//100].mean()/G0),float((T>=0).mean()),o,w]),flush=True)
