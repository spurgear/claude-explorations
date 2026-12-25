"""two flanks of one arm vs flanks of two different arms (same flake); plus arm-size coupling with errors; saved runs"""
from arms import *
from an2 import coarse
idx=np.full(W.shape,-1); idx[W]=np.arange(W.sum())
qi,ri=q[W],r[W]; up=np.where(ri>0)[0]; mir=idx[(qi+ri)[up]+R,-ri[up]+R]
up,mir=up[mir>=0],mir[mir>=0]
for s in (1,3,10):
  sa=[];di=[]
  for w in (0,3):
    a=[];b=[]
    for h in range(12):
        T=np.load(f'arms_h{h}.npz')[f's{s}']
        X=np.array([[coarse(z,w) for z in f] for f in T]).reshape(30,-1); mu=X.mean(0); mu=(mu[up]+mu[mir])/2  # history mean
        U=X[:,up]-mu; L=X[:,mir]-mu
        U/=np.linalg.norm(U,axis=1,keepdims=True); L/=np.linalg.norm(L,axis=1,keepdims=True); G=U@L.T
        a.append(np.diag(G).mean()); b.append(np.mean([G[i,j] for i in range(30) for j in range(30) if i!=j and i//6==j//6]))
    a,b=np.array(a),np.array(b);d=a-b
    print(f'sigma {s} blur {w}: flanks of one arm {a.mean():+.3f}, of two arms {b.mean():+.3f}, diff {d.mean():+.3f} +- {d.std(ddof=1)/12**.5:.3f}')
