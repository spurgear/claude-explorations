import sys, json; sys.path.insert(0, '/home/user/scratch/sup'); from toy import *
alpha, gamma = float(sys.argv[1]), float(sys.argv[2])
ms = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [10, 20, 40, 80]
for m in ms:
    W, b, p = train(m, alpha, gamma)
    L = evaluate(W, b, p); g = geometry(W)
    print(json.dumps(dict(alpha=alpha, gamma=gamma, m=m, loss=L, **g)), flush=True)
