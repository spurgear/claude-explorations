import numpy as np, glob, itertools as I
from arms import W, x, y, rad
F=sorted(glob.glob('arms_h*.npz'),key=lambda f:int(f[6:-4])); D=[np.load(f) for f in F]
iou=lambda a,b:(a&b).sum()/(a|b).sum()
print(len(D),'histories; steps',[int(d['n']) for d in D])
rows=[]
for s in [0,1,3,10,30]:
    w={1:[],2:[],3:[]};b=[];fl=[];cov={1:[],2:[],3:[]};diff=[]
    for hi,d in enumerate(D):
        A=d[f's{s}']>=0; M=len(A); ww={1:[],2:[],3:[]};bb=[]
        for m in range(M):
            for i,j in I.combinations(range(6),2):
                ww[min(j-i,6-j+i)].append(iou(A[m,i],A[m,j]))
        for m,k in I.combinations(range(M),2):
            for i in range(6):
                for j in range(6): bb.append(iou(A[m,i],A[k,j]))
        for k in w: w[k].append(np.mean(ww[k]))
        b.append(np.mean(bb) if bb else np.nan)
        e=D[(hi+1)%len(D)][f's{s}']>=0
        diff.append(np.mean([iou(A[0,i],e[0,j]) for i in range(6) for j in range(6)]))
        a=A.sum(-1).astype(float); a=(a-a.mean())/a.mean()
        for k in cov: cov[k].append([np.mean(a*np.roll(a,k,1)),np.mean(a*a)])
    ws=np.array([np.mean([w[1][h]*6+w[2][h]*6+w[3][h]*3])/15 for h in range(len(D))])
    b=np.array(b);g=ws-b
    print(f"sigma {s:>3}: within {ws.mean():.3f} (60 {np.mean(w[1]):.3f} 120 {np.mean(w[2]):.3f} 180 {np.mean(w[3]):.3f}) | other flake same history {b.mean():.3f} | gap {g.mean():+.4f} +- {g.std(ddof=1)/len(g)**.5:.4f} | other history {np.mean(diff):.3f}")
    if s: print('    arm-size sd %.3f; corr of arm-size deviations at 60/120/180: '%np.sqrt(np.mean([c[1] for c in cov[1]])),[round(float(np.sum([c[0] for c in cov[k]])/np.sum([c[1] for c in cov[k]])),2) for k in cov])
