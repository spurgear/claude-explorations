# E5: same as E4 but with label noise (irreducible noise, like real text): does the plateau excess
# (clean test loss) now scale like eta rather than eta^2, and how does it depend on beta and B?
import numpy as np, json, sys
import e3helpers as h
s = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
out = []
for B in [32, 128]:
    for beta in [0.0, 0.9, 0.97]:
        for eta in [0.005, 0.0025, 0.00125]:
            tl, _, _ = h.online(h.Wstart, 6000, lambda t: eta, lambda t: beta, B=B, seed=1, noise=s)
            d = dict(noise=s, B=B, beta=beta, eta=eta, plateau=float(tl[-40:].mean()), plateau_sd=float(tl[-40:].std()),
                     at3000=float(tl[55:60].mean()))
            out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open(f'e5_noise{s}.json', 'w'))
