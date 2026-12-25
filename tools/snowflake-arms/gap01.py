"""same flake minus same-history flake at low noise, with errors over histories"""
import numpy as np, itertools as I
from an2 import coarse
for s in (.01,.1):
  for w in (0,3):
    X=np.array([[[coarse(a,w) for a in f] for f in np.load(f'low_h{h}.npz')[f's{s}']] for h in range(8)])
    X-=X.mean((0,1,2)); X/=np.linalg.norm(X,axis=-1,keepdims=True)
    a=np.array([np.mean([x[m,i]@x[m,j] for m in range(2) for i,j in I.combinations(range(6),2)]) for x in X]); b=np.array([(x[0]@x[1].T).mean() for x in X])
    print(s,w,a.mean().round(3),b.mean().round(3),'gap',(a-b).mean().round(3),'se',((a-b).std(ddof=1)/8**.5).round(3))
