# (1) sampling accuracy (the RL reward) vs greedy accuracy; (2) long beta=0 run;
# (3) undertrained base (set NTR small) where RL can raise accuracy.
import sys, numpy as np
import rlcal as R
Pt = R.Pte; n = len(Pt); ix = np.arange(n)
def rep(W, name):
    P = R.softmax(R.Fte @ W); top = P.argmax(1); conf = P.max(1); corr = Pt[ix, top]
    samp = (P * Pt).sum(1).mean()
    bins = np.minimum((conf*15).astype(int), 14)
    ece = sum(abs(conf[bins==b].mean()-corr[bins==b].mean())*(bins==b).mean() for b in range(15) if (bins==b).any())
    o = np.argsort(conf); c = corr[o]; cn = np.cumsum(1-c)-(1-c); au = (c*cn).sum()/(c.sum()*(n-c.sum()))
    print(f"{name:22s} greedy acc {corr.mean():.3f} sampled acc {samp:.3f} conf {conf.mean():.3f} ece {ece:.3f} auroc {au:.3f}", flush=True)
print("Bayes acc", Pt.max(1).mean().round(3), "Bayes sampled (calibrated truth)", (Pt*Pt).sum(1).mean().round(3))
rep(R.W0, "base")
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
for beta in [0.0, 0.1]:
    W, out = R.run_rl(beta, steps=steps, log_every=steps)
    rep(W, f"RL beta={beta} {steps}st")
