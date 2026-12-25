import json,numpy as np
L=[json.loads(l) for l in open('repair.jsonl')]
for i,name in ((6,'all ice at t=300,450,600,800,1000,1200,end'),(7,'ice frozen in 300-600,600-900,900-1200,1200-end')):
    print(name)
    for k,a in (('swing',6.3),('swing',20),('const',None)):
        v=np.array([o[i] for o in L if o[0]==k and (a is None or o[1]==a)]);print(' ',k,a,v.mean(0).round(3),'se',(v.std(0,ddof=1)/len(v)**.5).round(3))
    c=np.array([o[i] for o in L if o[0]=='const']); print('   const by level, last column:',c[np.argsort([o[1] for o in L if o[0]=='const'])][:,-1].round(2))
