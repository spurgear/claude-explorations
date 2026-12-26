# E2: is the deterministic floor = eta^2 * Dbar / 8, where D is the curvature along the actual step
# (directional smoothness, spectral max-over-layers norm)? Also how often the loss goes up, and the
# normalized-GD analogue of Arora et al.'s stableness: r = eta*D / (2*<g, step direction>), loss rises iff r > 1.
import numpy as np, json
from net import *
X, Y, W0 = make(0)
_, Wstart, _ = train(X, Y, W0, 0.02, 0.95, 'nest', 3000)
out = []
for mode, beta in [('none', 0.0), ('nest', 0.95), ('hb', 0.95)]:
    for eta in [0.01, 0.0025]:
        Ls, W, _ = train(X, Y, Wstart, eta, beta, mode, 3000)
        Lc, _, _ = train(X, Y, W, eta, beta, mode, 2000, eta_sched=lambda t: eta*(1-t/2000))
        floor = Lc[-1]
        Ls2, _, recs = train(X, Y, W, eta, beta, mode, 500, rec=True)
        R = np.array(recs)  # L, Lnew, D, nuc, gdotdir
        D = R[:, 2]; gdir = R[:, 4]
        r = eta*D/(2*gdir) if mode == 'none' else None
        up = np.mean(R[:, 1] > R[:, 0])
        d = dict(mode=mode, beta=beta, eta=eta, excess=float(Ls2.mean()-floor), pred=float(eta**2*D.mean()/8),
                 Dmean=float(D.mean()), frac_up=float(up))
        if r is not None:
            d['r_median'] = float(np.median(r)); d['r_frac_gt1'] = float(np.mean(r > 1))
            d['two_step_inv'] = float(np.median(1/r[:-1] + 1/r[1:]))
        out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open('e2.json', 'w'))
