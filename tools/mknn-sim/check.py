import numpy as np
rng=np.random.default_rng(1)
for rho in [0.8, 0.5, 0.3, 0.96]:
    # grid integral of p(x,y)^2/(p(x)p(y)) for standard bivariate normal
    g=np.linspace(-12,12,3001); X,Y=np.meshgrid(g,g); h=g[1]-g[0]
    q=(X*X-2*rho*X*Y+Y*Y)/(1-rho*rho)
    pj=np.exp(-q/2)/(2*np.pi*np.sqrt(1-rho*rho)); pm=np.exp(-(X*X+Y*Y)/2)/(2*np.pi)
    I=(pj*pj/pm).sum()*h*h
    # sample mean of exp(pmi) over N joint draws (oracle, no kNN) -- heavy tails?
    def pmi_ratio(n):
        x=rng.standard_normal(n); y=rho*x+np.sqrt(1-rho*rho)*rng.standard_normal(n)
        return (np.exp(-((x*x-2*rho*x*y+y*y)/(1-rho*rho)-(x*x+y*y))/2)/np.sqrt(1-rho*rho))
    ms=[np.median([pmi_ratio(n).mean() for _ in range(50)]) for n in [10**3,10**4,10**5,10**6]]
    print(f"rho={rho}: grid integral={I:.3f}, 1/(1-rho^2)={1/(1-rho*rho):.3f}, median sample-mean of ratio at N=1e3..1e6: {[round(m,3) for m in ms]}")
