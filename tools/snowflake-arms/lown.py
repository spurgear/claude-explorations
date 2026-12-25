"""tiny local noise: how much is enough to break the symmetry?"""
import sys
from arms import *
job,nj=int(sys.argv[1]),int(sys.argv[2])
for h in range(job,8,nj):
    n=nsteps(h)
    np.savez_compressed(f"low_h{h}.npz",n=n,**{f"s{s}":np.array([arms(noisy(h,n,s,1000*h+m)) for m in range(2)],np.int16) for s in (1e-6,1e-4,1e-2,1e-1)})
