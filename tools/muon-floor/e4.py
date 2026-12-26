# E4: how the online plateau scales with eta, batch size B and Nesterov beta.
import numpy as np, json, sys, time
import e3helpers as h
out = []
for B in [8, 32, 128]:
    for beta in [0.0, 0.9, 0.97]:
        for eta in [0.01, 0.005, 0.0025]:
            tl, _, _ = h.online(h.Wstart, 5000, lambda t: eta, lambda t: beta, B=B, seed=1)
            d = dict(B=B, beta=beta, eta=eta, plateau=float(tl[-40:].mean()), plateau_sd=float(tl[-40:].std()))
            out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open('e4.json', 'w'))
