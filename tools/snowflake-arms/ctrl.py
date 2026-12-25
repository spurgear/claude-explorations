"""constant supply matched to the arithmetic mean of the swinging histories, + ice fraction of the wedge"""
import sys,json
from arms import *
from scipy.ndimage import gaussian_filter
job=int(sys.argv[1]); G0=np.sqrt(2e-4*8e-3)
den=gaussian_filter(W.astype(float),3)
def cz(a):
    f=np.zeros(W.shape); f[W]=a>=0; return (gaussian_filter(f,3)/np.maximum(den,1e-6))[W]
iu=np.triu_indices(6,1)
J=[(p,s,m) for p in (1,6.3,20) for s in (.1,1.) for m in range(4)]
for p,s,m in J[job::4]:
    g=G0*(1 if p==1 else (p-1/p)/(2*np.log(p)))
    n=grow(R,BETA,1.0,np.full(60,g),SEG,0.,0,STOP)[1]
    A=arms(grow(R,BETA,1.0,np.full(n,g),1,s,900+m,R-2)[0])>=0
    print(json.dumps([p,s,n,float(A.mean()),float(np.corrcoef(A.astype(float))[iu].mean()),float(np.corrcoef([cz(np.where(a,1,-1)) for a in A])[iu].mean())]),flush=True)
