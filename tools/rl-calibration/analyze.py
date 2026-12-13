# Compare RL'd models with (a) KL-optimal theory pi ∝ p0·exp(p0/beta) per question,
# (b) pure sharpening p0^alpha, (c) post-hoc temperature scaling. Also Bayes accuracy.
import sys, numpy as np, json
sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else "0"]
import rlcal as R
P0 = R.softmax(R.Fte @ R.W0); Pt = R.Pte; n = len(P0); ix = np.arange(n)
print("Bayes acc", Pt.max(1).mean().round(3), "base acc", Pt[ix, P0.argmax(1)].mean().round(3))
def stats(P, name):
    top = P.argmax(1); conf = P.max(1); corr = Pt[ix, top]
    bins = np.minimum((conf*15).astype(int), 14)
    ece = sum(abs(conf[bins==b].mean()-corr[bins==b].mean())*(bins==b).mean() for b in range(15) if (bins==b).any())
    o = np.argsort(conf); c = corr[o]; cn = np.cumsum(1-c)-(1-c); au = (c*cn).sum()/(c.sum()*(n-c.sum()))
    print(f"{name:28s} acc {corr.mean():.3f} conf {conf.mean():.3f} ece {ece:.3f} auroc {au:.3f}")
    return conf
stats(P0, "base")
# what does the base's own conf vs margin say
for beta in [0.0, 0.1, 0.3]:
    W, out = R.run_rl(beta, log_every=4000)
    P = R.softmax(R.Fte @ W); c_rl = stats(P, f"RL beta={beta}")
    if beta > 0:
        Th = P0 * np.exp(P0 / beta); Th /= Th.sum(1, keepdims=True)
        c_th = stats(Th, f"  theory p0·exp(p0/b)")
        print("    corr(RL conf, theory conf) = %.3f, mean abs diff %.3f" % (np.corrcoef(c_rl, c_th)[0,1], abs(c_rl-c_th).mean()))
    # best power sharpening matching mean conf
    best = None
    for a in np.linspace(1, 8, 141):
        S = P0**a; S /= S.sum(1, keepdims=True); d_ = abs(S.max(1).mean() - c_rl.mean())
        if best is None or d_ < best[0]: best = (d_, a, S)
    c_pw = stats(best[2], f"  power p0^{best[1]:.2f}")
    print("    corr(RL conf, power conf) = %.3f, mean abs diff %.3f" % (np.corrcoef(c_rl, c_pw)[0,1], abs(c_rl-c_pw).mean()))
    # post-hoc temperature scaling of RL logits fitted on first half, evaluated on whole (cheap)
    Z = R.Fte @ W; h = n//2
    def nll(T): Q = R.softmax(Z[:h]/T); return -(Pt[:h]*np.log(Q+1e-12)).sum(1).mean()
    Ts = np.linspace(0.5, 6, 111); T = Ts[np.argmin([nll(t) for t in Ts])]
    stats(R.softmax(Z/T), f"  RL temp-scaled T={T:.2f}")
    # how much does RL conf track base top-2 margin vs base conf?
    s0 = np.sort(P0, 1); margin = s0[:, -1] - s0[:, -2]
    print("    spearman RL conf vs base conf %.3f, vs base top-2 margin %.3f" % (
        np.corrcoef(np.argsort(np.argsort(c_rl)), np.argsort(np.argsort(P0.max(1))))[0,1],
        np.corrcoef(np.argsort(np.argsort(c_rl)), np.argsort(np.argsort(margin)))[0,1]))
