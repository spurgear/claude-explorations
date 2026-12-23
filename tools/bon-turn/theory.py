"""Linear proxy s with corr(s,z)=rho, Gaussian answers: E[gold|s] = a rho s - b rho^2 (s^2-1)/sqrt2, exactly.
Prints best-of-n turning points, and the exact quadratic for exponential tilting (idealised RL)."""
import numpy as np
from scipy.stats import norm
import bon as B
u=(np.arange(4_000_000)+.5)/4e6; s=norm.ppf(u); ns=np.unique(np.round(np.logspace(0,4.3,300)).astype(int))
E1=np.array([((u**(n-1)*n)*s).mean() for n in ns]); E2=np.array([((u**(n-1)*n)*s*s).mean() for n in ns]); d=B.dist(ns)
for zs in (1.5,2,2.5,3):
    b=1/np.sqrt(1+2*zs*zs); a=np.sqrt(1-b*b)
    for rho in (1,.97,.8):
        g=a*rho*E1-b*rho**2*(E2-1)/np.sqrt(2); i=g.argmax(); k=ns<=1000
        A=np.stack([d,-d*d],1)[k]; c,_,_,_=np.linalg.lstsq(A,g[k],rcond=None)
        print(f'z*={zs} rho={rho} n*={ns[i]} (1/P(z>z*)={1/norm.sf(zs):.0f}) alpha={c[0]:.2f} beta={c[1]:.2f} rms={np.sqrt(np.mean((A@c-g[k])**2)):.4f} | tilt: alpha={np.sqrt(2)*a*rho:.2f} beta={np.sqrt(2)*b*rho**2:.2f}')
