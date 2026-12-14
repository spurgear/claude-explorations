"""Tabular autoregressive 'questions': depth-3 trees, branching B, leaves map to answers.
Exact sequence distributions, RL by exact policy gradient (or sampled REINFORCE),
and three sharpening families: per-token temperature, sequence power, answer tilt."""
import numpy as np
D, B = 3, 4
L = B ** D

def make_trees(N, K=6, conc=0.5, seed=0, ans_mode="random"):
    rng = np.random.default_rng(seed)
    # node probs per level: level d has B**d nodes, each with B children
    P = [rng.dirichlet(np.full(B, conc), size=(N, B ** d)) for d in range(D)]
    if ans_mode == "random":
        ans = rng.integers(0, K, size=(N, L))
    return P, ans

def seq_probs(P):
    """P list of (N, B**d, B) -> (N, L) leaf probs"""
    s = P[0].reshape(-1, B)  # (N,B)
    for d in range(1, D):
        s = (s[:, :, None] * P[d]).reshape(s.shape[0], -1)
    return s

def ans_marginal(s, ans, K):
    N = s.shape[0]
    q = np.zeros((N, K))
    np.add.at(q, (np.arange(N)[:, None].repeat(L, 1), ans), s)
    return q

def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

def temp_family(P, a):
    return seq_probs([softmax(a * np.log(p + 1e-300)) for p in P])

def power_family(s, a):
    return softmax(a * np.log(s + 1e-300))

def tilt_family(s, qleaf, beta):
    return softmax(np.log(s + 1e-300) + qleaf / beta)

def exact_grad(theta, logP, qleaf, beta):
    """theta, logP: lists of (N, B**d, B) logits. Returns grads and policy probs.
    Objective: E_pi[q(ans)] - beta * KL(pi || p) at sequence level."""
    pis = [softmax(t) for t in theta]
    # bottom-up values
    V = qleaf  # (N, L) value of leaves
    Q = [None] * D
    for d in reversed(range(D)):
        pi = pis[d]
        kl = np.log(pi + 1e-300) - logP[d]
        Qd = V.reshape(pi.shape) - beta * kl
        Q[d] = Qd
        V = (pi * Qd).sum(-1)  # (N, B**d)
    # top-down reach probs
    grads = []
    reach = np.ones((pis[0].shape[0], 1))
    for d in range(D):
        pi = pis[d]
        Vd = (pi * Q[d]).sum(-1, keepdims=True)
        grads.append(reach[:, :, None] * pi * (Q[d] - Vd))
        reach = (reach[:, :, None] * pi).reshape(pi.shape[0], -1)
    return grads, pis

def sampled_grad(theta, qN, ans, rng, G=8, beta=0.0, logP=None):
    """REINFORCE with group-mean baseline; correct label sampled from q per sample-group."""
    pis = [softmax(t) for t in theta]
    N = pis[0].shape[0]
    K = qN.shape[1]
    # sample one label per tree per group (one 'instance' of the question)
    ystar = (qN.cumsum(1) > rng.random((N, 1))).argmax(1)
    grads = [np.zeros_like(t) for t in theta]
    node = np.zeros((N, G), dtype=int)
    choices = []
    nodes = []
    klsum = np.zeros((N, G))
    for d in range(D):
        pr = pis[d][np.arange(N)[:, None], node]  # (N,G,B)
        c = (pr.cumsum(-1) > rng.random((N, G, 1))).argmax(-1)
        if beta:
            klsum += np.log(pr[np.arange(N)[:, None], np.arange(G)[None], c]) - logP[d][np.arange(N)[:, None], node, c]
        nodes.append(node); choices.append(c)
        node = node * B + c
    leaf = node
    r = (ans[np.arange(N)[:, None], leaf] == ystar[:, None]).astype(float) - beta * klsum
    adv = r - r.mean(1, keepdims=True)
    for d in range(D):
        pr = pis[d][np.arange(N)[:, None], nodes[d]]
        oh = np.eye(B)[choices[d]]
        g = adv[:, :, None] * (oh - pr) / G
        np.add.at(grads[d], (np.arange(N)[:, None].repeat(G, 1), nodes[d]), g)
    return grads, pis
