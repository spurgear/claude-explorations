# Control: random unit row directions (no learning of W), only bias trained. Same loss eval.
import sys, json; sys.path.insert(0, '/home/user/scratch/sup'); from toy import *
alpha = float(sys.argv[1])
ms = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 20, 40, 80]
for m in ms:
    torch.manual_seed(1); W0 = torch.randn(n, m); W0 = W0 / W0.norm(dim=1, keepdim=True)
    W, b, p = train(m, alpha, 0.0, W=W0, train_W=False)
    L = evaluate(W, b, p); g = geometry(W)
    print(json.dumps(dict(alpha=alpha, ctrl='random_dirs_bias_only', m=m, loss=L, **g)), flush=True)
