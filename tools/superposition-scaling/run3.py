# Why is the learned geometry better than random? Look at sign structure of overlaps.
import sys, json; sys.path.insert(0, '/home/user/scratch/sup'); from toy import *
alpha, m = float(sys.argv[1]), int(sys.argv[2])
W, b, p = train(m, alpha, -1.0)
torch.save(dict(W=W, b=b), f'/home/user/scratch/sup/W_a{alpha}_m{m}.pt')
def stats(W):
    U = W / W.norm(dim=1, keepdim=True); G = U @ U.T; n_ = G.shape[0]
    off = G[~torch.eye(n_, dtype=bool)]
    return dict(mean=off.mean().item(), frac_pos=(off > 0).float().mean().item(),
                m_pos2=(m * (off.clamp(min=0) ** 2).mean()).item(), m_neg2=(m * (off.clamp(max=0) ** 2).mean()).item(),
                q99=off.quantile(0.99).item() if off.numel() < 16_000_000 else None, q01=off.quantile(0.01).item() if off.numel() < 16_000_000 else None)
torch.manual_seed(7); R = torch.randn_like(W)
print(json.dumps(dict(alpha=alpha, m=m, learned=stats(W), random=stats(R), loss=evaluate(W, b, p))), flush=True)
# eigen-spectrum of W^T W: is the frame tight (all m directions equally used)?
ev = torch.linalg.eigvalsh(W.T @ W); print(json.dumps(dict(evals_min_max_mean=[ev.min().item(), ev.max().item(), ev.mean().item()])))
