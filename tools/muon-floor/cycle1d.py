# 1D: sign descent (normalized GD in 1D) with EMA momentum, heavy-ball or Nesterov (nanochat style),
# on f = 0.5*S*x^2. Limit cycle: mean excess loss / (S*eta^2/8), averaged over 200 random starts
# (the start's offset on the eta-lattice matters in 1D). Also mean amplitude max|x|/eta.
import numpy as np
rng = np.random.default_rng(0)
def run(beta, nest, x0, eta=1.0, S=1.0, T=4000):
    x, m = x0, 0.0; xs = []
    for t in range(T):
        g = S*x
        m = beta*m + (1-beta)*g
        d = (1-beta)*g + beta*m if nest else m
        x -= eta*np.sign(d)
        if t > T//2: xs.append(x)
    xs = np.array(xs)
    return np.mean(0.5*S*xs**2)/(S*eta**2/8), np.max(np.abs(xs))/eta
x0s = rng.uniform(20, 40, 200)
print("beta | heavy-ball: excess/(S eta^2/8) mean [min,max], amp/eta | nesterov: same")
for beta in [0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.99]:
    out = []
    for nest in [False, True]:
        r = np.array([run(beta, nest, x0) for x0 in x0s])
        out.append(f"{r[:,0].mean():6.2f} [{r[:,0].min():5.2f},{r[:,0].max():6.2f}] amp {r[:,1].mean():5.2f}")
    print(f"{beta:4.2f} | {out[0]} | {out[1]}")
