# Accuracy and loss of "bag of values" strategies on the recall task (16 pairs, 64 values), no key matching at all.
import numpy as np
rng = np.random.default_rng(0); n, N, V = 200000, 16, 64
vals = rng.integers(0, V, (n, N)); q = rng.integers(0, N, n); y = vals[np.arange(n), q]
cnt = np.zeros((n, V)); np.add.at(cnt, (np.arange(n)[:, None], vals), 1)
distinct = (cnt > 0).sum(1)
print("mean distinct values in context:", distinct.mean().round(2), " P(any repeat):", (distinct < N).mean().round(3))
# 1) pick a random distinct in-context value
print("uniform over distinct values, acc:", (1 / distinct).mean().round(4))
# 2) pick a random slot (= frequency-weighted): acc = E[count(y)/N]
print("slot-weighted pick, acc:", (cnt[np.arange(n), y] / N).mean().round(4))
# 3) argmax of counts (mode), ties broken at random
noise = rng.random((n, V)) * 1e-3; pred = (cnt + noise).argmax(1)
print("mode of context values, acc:", (pred == y).mean().round(4))
# best possible loss without key matching: predict count/N
print("loss of p = count/N:", (-np.log(cnt[np.arange(n), y] / N)).mean().round(3), " vs log 64 =", np.log(64).round(3))
