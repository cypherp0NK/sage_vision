"""A small neural network that predicts where people look, written in NumPy.

The network gives every grid cell a score. A softmax over the cells turns the scores into a
probability map: "if someone glances at this design, how likely is it to be here?" Training
raises the probability of the places where people really looked.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import blur

MODEL_FILE = Path(__file__).with_name("model.npz")


@dataclass
class Batch:
    """Several designs stacked into one long table of cells."""

    x: np.ndarray  # (cells, features)
    counts: np.ndarray  # (cells,): fixations that landed in each cell
    starts: np.ndarray  # index of each design's first cell

    @classmethod
    def stack(cls, xs: list[np.ndarray], counts: list[np.ndarray]) -> "Batch":
        sizes = [len(x) for x in xs]
        return cls(np.concatenate(xs), np.concatenate(counts), np.cumsum([0, *sizes[:-1]]))


def log_softmax(scores: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Log-probabilities, normalised separately for each design."""
    sizes = np.diff([*starts, len(scores)])
    peak = np.repeat(np.maximum.reduceat(scores, starts), sizes)
    total = np.add.reduceat(np.exp(scores - peak), starts)
    return scores - peak - np.repeat(np.log(total), sizes)


class AttentionNet:
    """features -> tanh layer -> tanh layer -> one score per cell."""

    def __init__(self, weights: list[np.ndarray]):
        self.weights = weights  # [W1, b1, W2, b2, W3]

    @classmethod
    def random(cls, inputs: int, hidden: tuple[int, int], rng: np.random.Generator):
        a, b = hidden

        def layer(n_in: int, n_out: int) -> np.ndarray:
            return (rng.standard_normal((n_in, n_out)) / np.sqrt(n_in)).astype(np.float32)

        zeros = lambda n: np.zeros(n, dtype=np.float32)  # noqa: E731
        return cls([layer(inputs, a), zeros(a), layer(a, b), zeros(b), 0.1 * layer(b, 1)])

    def scores(self, x: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2, w3 = self.weights
        return (np.tanh(np.tanh(x @ w1 + b1) @ w2 + b2) @ w3)[:, 0]

    def loss_and_gradient(self, batch: Batch) -> tuple[float, list[np.ndarray]]:
        """Average surprise per fixation (in nats), and its gradient by backpropagation."""
        w1, b1, w2, b2, w3 = self.weights
        h1 = np.tanh(batch.x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        log_p = log_softmax((h2 @ w3)[:, 0], batch.starts)
        total = batch.counts.sum()
        loss = -float(batch.counts @ log_p) / total

        # For softmax with this loss, d(loss)/d(score) = predicted - observed.
        sizes = np.diff([*batch.starts, len(log_p)])
        looks = np.repeat(np.add.reduceat(batch.counts, batch.starts), sizes)
        d3 = ((np.exp(log_p) * looks - batch.counts) / total)[:, None].astype(batch.x.dtype)
        d2 = (d3 @ w3.T) * (1 - h2**2)  # tanh' = 1 - tanh^2
        d1 = (d2 @ w2.T) * (1 - h1**2)
        return loss, [batch.x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3]


class Ensemble:
    """The average prediction of several networks, which is steadier than any one of them."""

    def __init__(self, nets: list[AttentionNet], columns: np.ndarray, smooth: float = 1.0):
        self.nets = nets
        self.columns = columns  # which features the networks use
        self.smooth = smooth

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Probability map, shaped (rows, columns) and summing to 1."""
        rows, cols = features.shape[:2]
        x = features.reshape(rows * cols, -1)[:, self.columns].astype(np.float32)
        start = np.array([0])
        maps = [np.exp(log_softmax(net.scores(x).astype(float), start)) for net in self.nets]
        p = blur(np.mean(maps, axis=0).reshape(rows, cols), self.smooth)
        return p / p.sum()

    def save(self, path: Path = MODEL_FILE, **extra: np.ndarray) -> None:
        arrays = {
            f"net{i}_{j}": w for i, net in enumerate(self.nets) for j, w in enumerate(net.weights)
        }
        np.savez_compressed(
            path, count=len(self.nets), columns=self.columns, smooth=self.smooth, **arrays, **extra
        )

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> "Ensemble":
        with np.load(path) as f:
            nets = [
                AttentionNet([f[f"net{i}_{j}"] for j in range(5)]) for i in range(int(f["count"]))
            ]
            return cls(nets, f["columns"], float(f["smooth"]))


def train(
    xs: list[np.ndarray],
    counts: list[np.ndarray],
    held_xs: list[np.ndarray],
    held_counts: list[np.ndarray],
    *,
    seed: int = 0,
    hidden: tuple[int, int] = (48, 24),
    epochs: int = 40,
    patience: int = 6,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 16,
) -> tuple[AttentionNet, float]:
    """Adam, stopping when designs held back from training stop improving."""
    rng = np.random.default_rng(seed)
    net = AttentionNet.random(xs[0].shape[1], hidden, rng)
    mean = [np.zeros_like(w) for w in net.weights]
    square = [np.zeros_like(w) for w in net.weights]
    held = Batch.stack(held_xs, held_counts)
    best, best_weights, waited, step = np.inf, net.weights, 0, 0
    for _ in range(epochs):
        order = rng.permutation(len(xs))
        for i in range(0, len(order), batch_size):
            pick = order[i : i + batch_size]
            batch = Batch.stack([xs[k] for k in pick], [counts[k] for k in pick])
            _, gradient = net.loss_and_gradient(batch)
            step += 1
            updated = []
            for k, (w, g) in enumerate(zip(net.weights, gradient, strict=True)):
                mean[k] = 0.9 * mean[k] + 0.1 * g
                square[k] = 0.999 * square[k] + 0.001 * g**2
                m, s = mean[k] / (1 - 0.9**step), square[k] / (1 - 0.999**step)
                decay = weight_decay * w if w.ndim == 2 else 0.0
                change = learning_rate * (m / (np.sqrt(s) + 1e-8) + decay)
                updated.append((w - change).astype(w.dtype))
            net.weights = updated
        log_p = log_softmax(net.scores(held.x).astype(float), held.starts)
        loss = -float(held.counts @ log_p) / held.counts.sum()
        if loss < best:
            best, best_weights, waited = loss, net.weights, 0
        else:
            waited += 1
            if waited >= patience:
                break
    return AttentionNet(best_weights), best
