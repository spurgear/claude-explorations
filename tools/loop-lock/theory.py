"""Survival of a loop when the per-step escape hazard at T=1 is h(n), re-tempered to T.
m = number of equally likely ways to leave. Prints P(still looping after n steps)."""
import numpy as np

def temper(h, T, m):
    stay = (1 - h) ** (1 / T)
    leave = m * (h / m) ** (1 / T)
    return leave / (stay + leave)

if __name__ == "__main__":
    n = np.arange(1, 10**7 + 1, dtype=float)
    marks = [10, 100, 1000, 10**5, 10**7]
    sources = {
        "power tail, h=1.5/(n+1.5)": 1.5 / (n + 1.5),
        "constant, h=0.1": np.full_like(n, 0.1),
        "saturating at n=256": 1.5 / (np.minimum(n, 256) + 1.5),
    }
    # defective: a share w of runs never end, the rest have tail (1+n)^-1
    w = 0.02
    S = lambda k: w + (1 - w) / (1 + k)
    sources["2% endless runs"] = 1 - S(n) / S(n - 1)
    for name, h in sources.items():
        for T in (1.5, 1.2, 1.0, 0.9, 0.8, 0.7, 0.5):
            for m in ((15,) if T != 0.8 else (15, 1)):
                s = np.exp(np.cumsum(np.log1p(-temper(h, T, m))))
                print(f"{name:28s} T={T:<4} m={m:<3}", " ".join(f"{s[k-1]:.2e}" for k in marks))
