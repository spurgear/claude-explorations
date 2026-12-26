# E9: seed check for the momentum ratio (label noise 0.5, B=32, eta=0.0025), polar vs Frobenius-normalised,
# and the Nesterov-corrected sqrt(N_eff) prediction.
import numpy as np, json
import e3helpers as h
def neff(b):  # noise variance factor of nanochat-style Nesterov direction d = (1-b)^2... see doc
    var = ((1-b)*(1+b))**2 + b**4*(1-b)/(1+b)
    return 1/var
out = []
for mode in ['nest', 'fro']:
    res = {}
    for beta in [0.0, 0.9, 0.97]:
        res[beta] = [h.online(h.Wstart, 6000, lambda t: 0.0025, lambda t: beta, mode=mode, B=32, seed=s, noise=0.5)[0][-40:].mean() for s in [1, 5, 6]]
    for beta in [0.9, 0.97]:
        rat = np.array(res[beta])/np.array(res[0.0])
        d = dict(mode=mode, beta=beta, ratio_mean=float(rat.mean()), ratio_sd=float(rat.std()),
                 pred_sqrt_neff_nesterov=float(np.sqrt(neff(beta))), pred_sqrt_tau=float(np.sqrt((1+beta)/(1-beta))),
                 plateaus=[float(x) for x in res[beta]], plateaus_beta0=[float(x) for x in res[0.0]])
        out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open('e9.json', 'w'))
