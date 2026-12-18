# Influence of token j on the last position after H layers of uniform causal attention,
# with and without a residual path: rows of A^H vs ((I+A)/2)^H, A = Cesaro (A_ij = 1/i, j<=i).
import numpy as np, sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 33
A = np.tril(np.ones((N, N))) / np.arange(1, N + 1)[:, None]
for H in [1, 2, 4, 8]:
    for name, M in [("no-res", A), ("res", (np.eye(N) + A) / 2)]:
        r = np.linalg.matrix_power(M, H)[-1]
        q = [r[0], r[N // 4], r[N // 2], r[3 * N // 4], r[-2], r[-1]]
        print(f"H={H} {name:6s} first {q[0]:.4f} q1 {q[1]:.4f} mid {q[2]:.4f} q3 {q[3]:.4f} 2nd-last {q[4]:.4f} last {q[5]:.4f}  first/mid {q[0]/q[2]:.1f}")
