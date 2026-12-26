# E8: in the noisy regime, is Nesterov momentum just a bigger learning rate? Train from the random init
# (label noise 0.5, B=32) and compare whole loss curves: (eta, beta) vs (k*eta, beta=0).
import numpy as np, json
import e3helpers as h
out = []
pts = [1, 4, 10, 20, 40, 80, 119]  # x50 steps
for eta, beta in [(0.0025, 0.0), (0.0025, 0.9), (0.0075, 0.0), (0.0025, 0.97), (0.015, 0.0), (0.0125, 0.0)]:
    tl, _, _ = h.online(h.W0, 6000, lambda t: eta, lambda t: beta, B=32, seed=1, noise=0.5)
    d = dict(eta=eta, beta=beta, curve={str(p*50): round(float(tl[p]), 5) for p in pts}, plateau=float(tl[-40:].mean()))
    out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open('e8.json', 'w'))
