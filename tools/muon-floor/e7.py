# E7: (a) plain SGD at a small LR, beta 0 vs 0.97 (is the plateau beta-independent, as theory for the
# EMA form says?). (b) Warmdowns with label noise 0.5, B=32, Muon (polar + Nesterov), from a beta=0.97 plateau.
import numpy as np, json
import e3helpers as h
out = []
for beta in [0.0, 0.9, 0.97]:
    tl, _, _ = h.online(h.Wstart, 6000, lambda t: 0.05, lambda t: beta, mode='sgd', B=32, seed=1, noise=0.5)
    d = dict(part='a', mode='sgd', eta=0.05, beta=beta, plateau=float(tl[-40:].mean()), sd=float(tl[-40:].std()))
    out.append(d); print(json.dumps(d), flush=True)
eta = 0.0025
_, W97, b97 = h.online(h.Wstart, 4000, lambda t: eta, lambda t: 0.97, B=32, seed=1, noise=0.5)
K = 3000
for name, ef, bf in [
    ('constant', lambda t: eta, lambda t: 0.97),
    ('momentum 0.97->0.90 only', lambda t: eta, lambda t: 0.97 - 0.07*t/K),
    ('momentum 0.97->0 only', lambda t: eta, lambda t: 0.97 - 0.97*t/K),
    ('LR ->0 only', lambda t: eta*(1-t/K), lambda t: 0.97),
    ('LR ->0 and momentum ->0.90 (nanochat)', lambda t: eta*(1-t/K), lambda t: 0.97 - 0.07*t/K),
    ('LR ->0, momentum 0.97->0.99', lambda t: eta*(1-t/K), lambda t: 0.97 + 0.02*t/K),
    ('LR ->0, momentum 0.97->0', lambda t: eta*(1-t/K), lambda t: 0.97 - 0.97*t/K)]:
    finals = []
    for seed in [2, 3, 4]:
        tl, _, _ = h.online(W97, K, ef, bf, seed=seed, bufs=b97, B=32, noise=0.5)
        finals.append(tl[-5:].mean())
    d = dict(part='b', warmdown=name, final=float(np.mean(finals)), final_se=float(np.std(finals)/np.sqrt(3)))
    out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open('e7.json', 'w'))
