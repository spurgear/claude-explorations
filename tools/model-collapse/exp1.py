# replace vs accumulate: types surviving and Kimura loss time
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
from math import log
G = 400
for mode in ['replace', 'accumulate']:
    p, h, lost, _ = d.run(mode, G)
    print(mode, [(x['g'], x['types'], round(x['tvd'],3), round(x['tailmass'],4)) for x in h if x['g'] in (1,10,50,100,200,400)])
    if mode == 'replace':
        # compare mean loss time with Kimura haploid t0(p) = -2N p ln p/(1-p), tokens in bins of N*pbar
        lam = d.N * d.pbar
        for lo, hi in [(0.5,1),(1,2),(2,4),(4,8),(8,16),(16,32)]:
            idx = (lam >= lo) & (lam < hi) & (lost > 0)
            allidx = (lam >= lo) & (lam < hi)
            pr = d.pbar[allidx]
            kim = np.mean(-2*d.N*pr*np.log(pr)/(1-pr))
            print(f'  N*p in [{lo},{hi}): n={allidx.sum()} lost_by_{G}={idx.sum()} mean_loss_gen={lost[idx].mean():.1f} kimura={kim:.1f}')
print('pi^2/6 accumulate error check below')
