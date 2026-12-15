# Toy model of superposition (Liu, Liu & Gore 2025 setup): y = ReLU(W W^T x + b), x_i = Bern(p_i)*U(0,2)
import torch, math, sys, json
torch.set_num_threads(1)
import os
n, E = int(os.environ.get("NFEAT", 1000)), 1.0
def probs(alpha):
    p = torch.arange(1, n+1, dtype=torch.float64) ** (-alpha); p = p / p.sum() * E
    return p.clamp(max=1.0).float()
def sample(p, B, g=None):
    u = (torch.rand(B, n, generator=g) < p).float()
    return u * 2 * torch.rand(B, n, generator=g)
def loss_fn(W, b, x):
    y = torch.relu((x @ W) @ W.T + b)
    return ((y - x) ** 2).sum(1).mean()
def decay(W, gamma, lr):
    with torch.no_grad():
        if gamma >= 0: W -= lr * gamma * W
        else:
            nr = W.norm(dim=1, keepdim=True).clamp(min=1e-8)
            W -= lr * gamma * W * (1 / nr - 1)
def train(m, alpha, gamma, steps=3000, B=1024, lr0=1e-2, seed=0, W=None, train_W=True):
    torch.manual_seed(seed); p = probs(alpha)
    if W is None: W = (torch.randn(n, m) / math.sqrt(m))
    W = W.clone().requires_grad_(train_W)
    b = torch.zeros(n, requires_grad=True)
    params = [b] + ([W] if train_W else [])
    opt = torch.optim.Adam(params, lr=lr0)
    for t in range(steps):
        lr = lr0 * min(1, t / 300) * 0.5 * (1 + math.cos(math.pi * t / steps))
        for g_ in opt.param_groups: g_['lr'] = lr
        x = sample(p, B); L = loss_fn(W, b, x)
        opt.zero_grad(); L.backward(); opt.step()
        if train_W: decay(W.data, gamma, lr)
    return W.detach(), b.detach(), p
def evaluate(W, b, p, N=200000):
    g = torch.Generator().manual_seed(123); tot = 0
    with torch.no_grad():
        for _ in range(N // 20000): tot += loss_fn(W, b, sample(p, 20000, g)).item()
    return tot / (N // 20000)
def geometry(W):
    m = W.shape[1]; nr = W.norm(dim=1); phi = (nr > 0.5).float().mean().item()
    idx = (nr > 0.5).nonzero().squeeze(1)
    if len(idx) < 2: return dict(phi=phi, m_cos2=float('nan'), maxcos=float('nan'), welch=float('nan'))
    U = W[idx] / nr[idx, None]; G = U @ U.T; k = len(idx)
    off = G[~torch.eye(k, dtype=bool)]
    welch = math.sqrt(max(k - m, 0) / (m * (k - 1))) if k > m else 0.0
    return dict(phi=phi, k=k, m_cos2=(m * (off ** 2).mean()).item(), maxcos=off.abs().max().item(), welch=welch)
