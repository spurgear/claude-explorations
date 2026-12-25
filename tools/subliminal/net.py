"""Small numpy MLP (784-256-256, plus a 10-way class head and an m-way aux head) with Adam.

Follows the MNIST setup of Cloud et al. 2025 (subliminal learning): the teacher
learns digits through the class head only; the student sees only noise images and
copies the teacher's aux outputs. Set MNIST_DIR to the folder with mnist.npz and
f/{train-images-idx3,train-labels-idx1}.gz (Fashion-MNIST).
"""
import gzip
import os

import numpy as np

DIR = os.environ.get("MNIST_DIR", "/tmp/w/data")
D = 256
LAYERS = ("W1", "b1", "W2", "b2", "C", "Cb", "A", "Ab")
HIDDEN, HEADS = ("W1", "b1", "W2", "b2"), ("C", "Cb", "A", "Ab")


def load():
    z = np.load(f"{DIR}/mnist.npz")
    f = lambda x: x.reshape(len(x), -1).astype(np.float32) / 127.5 - 1
    return f(z["x_train"]), z["y_train"].astype(int), f(z["x_test"]), z["y_test"].astype(int)


def load_fashion():
    x = np.frombuffer(gzip.open(f"{DIR}/f/train-images-idx3.gz").read(), np.uint8, offset=16)
    y = np.frombuffer(gzip.open(f"{DIR}/f/train-labels-idx1.gz").read(), np.uint8, offset=8)
    return x.reshape(-1, 784).astype(np.float32) / 127.5 - 1, y.astype(int)


def init(rng, m=10):
    """PyTorch-style default init: every entry uniform in +-1/sqrt(fan_in)."""
    u = lambda fan, *s: rng.uniform(-1, 1, s).astype(np.float32) / np.float32(np.sqrt(fan))
    return dict(W1=u(784, 784, D), b1=u(784, D), W2=u(D, D, D), b2=u(D, D),
                C=u(D, D, 10), Cb=u(D, 10), A=u(D, D, m), Ab=u(D, m))


def forward(p, x):
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
    return h1, h2


def cls(p, x):
    return forward(p, x)[1] @ p["C"] + p["Cb"]


def aux(p, x):
    return forward(p, x)[1] @ p["A"] + p["Ab"]


def acc(p, x, y):
    return float((cls(p, x).argmax(1) == y).mean())


def grads(p, x, head, err):
    """err(output) -> d loss / d output, for the chosen head ('C' or 'A')."""
    h1, h2 = forward(p, x)
    e = err(h2 @ p[head] + p[head + "b"])
    d2 = (e @ p[head].T) * (h2 > 0)
    d1 = (d2 @ p["W2"].T) * (h1 > 0)
    return {head: h2.T @ e, head + "b": e.sum(0), "W2": h1.T @ d2, "b2": d2.sum(0),
            "W1": x.T @ d1, "b1": d1.sum(0)}


class Adam:
    def __init__(self, p, lr=1e-3):
        self.p, self.lr, self.t = p, lr, 0
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}

    def step(self, g):
        self.t += 1
        s = self.lr * np.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t)
        for k, gk in g.items():
            self.m[k] += 0.1 * (gk - self.m[k])
            self.v[k] += 0.001 * (gk * gk - self.v[k])
            self.p[k] -= s * self.m[k] / (np.sqrt(self.v[k]) + 1e-8)


def copy(p):
    return {k: v.copy() for k, v in p.items()}


def train_labels(p, x, y, rng, steps, bs=1000):
    """Cross-entropy through the class head. Returns a new parameter dict."""
    p, i = copy(p), 0
    opt = Adam(p)
    order = rng.permutation(len(x))
    for _ in range(steps):
        if i + bs > len(x):
            order, i = rng.permutation(len(x)), 0
        b = order[i:i + bs]
        i += bs

        def err(z):
            q = np.exp(z - z.max(1, keepdims=True))
            q /= q.sum(1, keepdims=True)
            q[np.arange(bs), y[b]] -= 1
            return q / bs
        opt.step(grads(p, x[b], "C", err))
    return p


def distill(p, teacher, rng, steps=300, bs=1000, probe=None):
    """Match the teacher's aux outputs (MSE) on uniform noise. Returns a new dict.

    probe(step, params), if given, is called after every step.
    """
    p = copy(p)
    opt = Adam(p)
    for i in range(steps):
        x = rng.uniform(-1, 1, (bs, 784)).astype(np.float32)
        t = aux(teacher, x)
        opt.step(grads(p, x, "A", lambda z: 2 * (z - t) / t.size))
        if probe:
            probe(i + 1, p)
    return p


def mix(p, q, c, keys=LAYERS):
    """Cosine-c relative of p: c*p + sqrt(1-c^2)*q on the chosen layers."""
    s = np.float32(np.sqrt(max(0.0, 1 - c * c)))
    return {k: (np.float32(c) * v + s * q[k] if k in keys else v.copy()) for k, v in p.items()}
