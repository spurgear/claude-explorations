import json,numpy as np,collections as C
d=C.defaultdict(list)
for l in open('more.jsonl'):
    k,h,p,s,o=json.loads(l); d[k,p,s].append((h,o))
for K in sorted(d):
    v=np.array([o for h,o in sorted(d[K])],float)
    if K[0]=='C':
        c=np.array([o for h,o in sorted(d['C',1.,0])],float); v=v/c-1
        print(K,'arm size change, starved arm then 60,120,180,240,300:',v.mean(0).round(3),'se',(v.std(0,ddof=1)/len(v)**.5).round(3))
    else: print(K,v.mean(0).round(3),'se',(v.std(0,ddof=1)/len(v)**.5).round(3))
