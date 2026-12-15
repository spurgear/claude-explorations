# Extra runs: beta2 variants, a second seed, and how far rare rows rotate from their init.
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/docs/explorations/tools/rare-rows')
import toy
spec = json.loads(sys.argv[1])
opt, lr, kw = spec['opt'], spec['lr'], spec.get('kw', {})
seed = kw.get('seed', 0)
r,p,c = toy.make(seed); E0 = r.normal(0, kw.get('init',0.8), (toy.V, toy.d))  # same draw as train()'s init
ex,cnt,E = toy.train(opt, lr, **kw)
cos = (E*E0).sum(1)/np.linalg.norm(E,axis=1)/np.linalg.norm(E0,axis=1)
edges=[(1e3,1e9),(100,1e3),(30,100),(10,30),(3,10)]
cb=[round(float(cos[(cnt>=a)&(cnt<b)].mean()),3) for a,b in edges]
nb=[round(float(np.linalg.norm(E,axis=1)[(cnt>=a)&(cnt<b)].mean()/np.sqrt(toy.d)),2) for a,b in edges]
print(json.dumps(dict(opt=opt,lr=lr,kw=kw,buckets=[round(b,3) for b in toy.buckets(ex,cnt)][:5],
  mean_weighted=round(float((ex*cnt).sum()/cnt.sum()),4),cos_to_init=cb,rms_per_coord=nb)))
