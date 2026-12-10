# (a) fixed-LR view: optimal cooldown fraction at each fixed LR; (b) where cooldown removes loss, by eigen-direction
sys_path_fix = __import__('sys').path.insert(0, '/home/user/scratch')
import numpy as np, sys
sys.argv = ['x', '1.5', '0.5', '0.0']
import cooldown as C
from multiprocessing import Pool
cs = [0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
grids = {'sgd': [0.0317, 0.05, 0.08, 0.13], 'muon': [0.0075, 0.012, 0.019, 0.03]}
jobs = [(o, c, lr, s) for o in grids for c in cs for lr in grids[o] for s in range(4)]
if __name__ == '__main__':
    with Pool(4) as p: res = p.map(C.run, jobs)
    out = {}
    for o, c, lr, s, L in res: out.setdefault((o, lr, c), []).append(L)
    for o in grids:
        print('==', o, 'rows=fixed lr, cols=cooldown', cs)
        for lr in grids[o]:
            vals = [np.mean(out[(o, lr, c)]) for c in cs]
            print(f'  lr {lr:<7}', ' '.join(f'{v:.4f}' for v in vals), ' best cd', cs[int(np.argmin(vals))])
