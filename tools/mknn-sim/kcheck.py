import sys; sys.path.insert(0,'.')
from mknn_lib import *
N=32768
A,B=gauss(N,2,0.5)
for k in [1,3,10,30,100]:
    o=mknn(A,B,k); print(f"d=2 sigma=0.5 N={N} k={k}: overlap={o:.4f} enrichment={o*(N-1)/k:.2f} (theory plateau 7.72)", flush=True)
