"""Where does the true label rank for test pairs after memorization? Runs grok.py for 600 steps (f64, no WD)."""
import sys, runpy, numpy as np
sys.argv = ['grok.py', 'rank', 'f64', 'sce', '0', '0', '1e-8', '600']
g = runpy.run_path(sys.argv[0].replace('grok.py', '') + '/mnt/project-files/docs/explorations/tools/softmax-collapse/grok.py')
z = g['fwd'](g['te'])[2]; y = g['yte']; P = g['P']; tr = g['tr']; ytr = g['ytr']
rank = (z > z[np.arange(len(y)), y][:, None]).sum(1)   # 0 = top
print('test true-label rank: frac at bottom (rank P-1) = %.3f, median rank %d of %d' % ((rank == P - 1).mean(), np.median(rank), P - 1))
# how many training examples share a row or column with each test pair and so push its label down?
seen_row = {}; 
for (a, b), c in zip(tr, ytr): seen_row.setdefault(('a', a), set()).add(c); seen_row.setdefault(('b', b), set()).add(c)
never = np.mean([c not in seen_row.get(('a', a), set()) and c not in seen_row.get(('b', b), set()) for (a, b), c in zip(g['te'], y)])
print('frac of test pairs whose label never appears as a target in their a-row or b-column of the train set: %.3f' % never)
