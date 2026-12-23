import json,sys,collections,numpy as np
g=collections.defaultdict(list)
for l in open(sys.argv[1]): r=json.loads(l); g[r.get('kind','round2'),r.get('w',64),r['N']].append(r)
for k,v in sorted(g.items()):
    f=lambda q:' '.join(f'{r[q]:.3g}' for r in v); m=lambda q:np.mean([r[q] for r in v])
    print(*k,'seeds',len(v),'| corr %.3f | peak n %s | peak %.3f | end %.3f (%s)'%(m('corr'),f('peak_n'),m('peak'),m('end'),f('end')),
      '| rms %s | recal end random %.2f tail %.2f'%(f('fit_rms'),np.mean([r['recal']['random100'][-1] for r in v]),np.mean([r['recal']['tail100'][-1] for r in v])) if 'recal' in v[0] else '')
