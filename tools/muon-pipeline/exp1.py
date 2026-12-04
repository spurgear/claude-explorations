import sys; sys.path.insert(0,'.')
import numpy as np
from pe import *
xs = np.logspace(-5,0,2001)
for name,c in [('PolarExpress',PE),('KellerJordan',KJ)]:
    y = scalar(xs,c)
    # threshold where output first reaches 0.5
    t = xs[np.argmax(y>=0.5)]
    hi = y[xs>=t]
    print(f"{name}: x where p(x) first >=0.5: {t:.2e}; on [t,1]: min {hi.min():.3f} max {hi.max():.3f}; p(1e-4)={scalar(1e-4,c):.3f} p(1e-3)={scalar(1e-3,c):.3f} p(1e-2)={scalar(1e-2,c):.3f} p(1/1.01)={scalar(1/1.01,c):.3f}")
    # after the first 1..5 steps, slope at zero
    print("  slope at 0:", np.prod([a for a,_,_ in c]))
