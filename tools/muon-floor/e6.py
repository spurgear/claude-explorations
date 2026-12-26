# E6: which part makes momentum raise the noisy plateau: normalising at all, or the polar map?
# Same setup as E5 (label noise 0.5, B=32), three update rules, Nesterov beta in {0, 0.9, 0.97}.
import numpy as np, json
import e3helpers as h
out = []
for mode, etas in [('nest', [0.0025]), ('fro', [0.0025]), ('sgd', [0.5, 0.25])]:
    for eta in etas:
        for beta in [0.0, 0.9, 0.97]:
            tl, _, _ = h.online(h.Wstart, 6000, lambda t: eta, lambda t: beta, mode=mode, B=32, seed=1, noise=0.5)
            d = dict(mode=mode, eta=eta, beta=beta, plateau=float(tl[-40:].mean()), sd=float(tl[-40:].std()))
            out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open('e6.json', 'w'))
