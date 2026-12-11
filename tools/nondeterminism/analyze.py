import numpy as np
for t in ["bf16", "bf16head32", "fp32", "bf16same"]:
    try: r = np.load(f"/home/user/scratch/res_{t}_0.npz")
    except FileNotFoundError: continue
    m, g, d = r["marg"], r["gap"], r["div"]
    nd = (d >= 0).sum()
    print(f"{t}: steps {len(m)}, diverged {nd}, flips/step {nd/len(m):.2e}, steps with margin<=2*gap {(m <= 2*g).sum()}, margin<=gap {(m <= g).sum()}")
    print("   frac margin < x:", {x: float((m < x).mean()) for x in [1e-5, 1e-4, 1e-3, 1e-2, 0.0625, 0.25, 1]})
    print("   min margin", m.min(), "smallest 5", np.sort(m)[:5])
