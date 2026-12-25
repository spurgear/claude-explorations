"""A: size of the shared swings; B: when the noise acts; C: starve one arm."""
import sys, json
from arms import *
from scipy.ndimage import gaussian_filter
job,nj=int(sys.argv[1]),int(sys.argv[2])
den=gaussian_filter(W.astype(float),3)
def cz(a):
    f=np.zeros(W.shape); f[W]=a>=0; return (gaussian_filter(f,3)/np.maximum(den,1e-6))[W]
def sim(A):   # mean Pearson r between arms of one flake: exact cells, blurred
    iu=np.triu_indices(6,1)
    return [float(np.corrcoef(X)[iu].mean()) for X in ((A>=0).astype(float),np.array([cz(a) for a in A]))]
G0=np.sqrt(2e-4*8e-3)
jobs=[('A',h,a,s) for h in range(8) for a in (1,2,6.3,20) for s in (.1,1.)]+[('B',h,w,.1) for h in range(8) for w in (0,1,2)]+[('C',h,m,0) for h in range(12) for m in (1.,.8,0.)]
for J in jobs[job::nj]:
    k,h,p,s=J
    if k=='A':
        g=G0*p**np.random.default_rng(h).uniform(-1,1,60)
        n=grow(R,BETA,1.0,g,SEG,0.,0,STOP)[1]
        r=[sim(arms(grow(R,BETA,1.0,np.repeat(g,SEG)[:n],1,s,50*h+m,R-2)[0])) for m in range(2)]
        out=np.mean(r,0).tolist()+[n]
    else:
        n=nsteps(h); g=np.repeat(history(h),SEG)[:n]
        if k=='B': out=sim(arms(grow(R,BETA,1.0,g,1,s,h,R-2,p*n//3,(p+1)*n//3)[0]))
        else:
            mult=np.where((abs(ang)<30)&(rad>25),p,1.0)
            out=(arms(grow(R,BETA,1.0,g,1,0.,0,R-2,0,10**9,mult)[0])>=0).sum(1).tolist()
    print(json.dumps([k,h,p,s,out]),flush=True)
