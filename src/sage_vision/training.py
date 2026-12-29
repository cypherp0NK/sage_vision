"""Train the attention model on UEyes and measure it on designs it has never seen."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import metrics
from .analysis import box_mask
from .clutter import clutter_measures
from .data import Design, load
from .features import CONTENT, FEATURES, blur, extract
from .model import MODEL_FILE, AttentionNet, Ensemble, train

ALL = np.arange(len(FEATURES))
POSITION_ONLY = ALL[len(CONTENT) :]


def _prepare(design: Design) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(design.path) as image:
        return extract(image).astype(np.float32), clutter_measures(image)


def centre_guess(shape: tuple[int, int], width: float = 0.25) -> np.ndarray:
    """A plain bump in the middle: what you would guess without seeing the design."""
    rows, cols = shape
    y = (np.arange(rows) + 0.5) / rows - 0.5
    x = (np.arange(cols) + 0.5) / cols - 0.5
    p = np.exp(-0.5 * (y[:, None] ** 2 + x[None, :] ** 2) / width**2)
    return p / p.sum()


def map_from_people(counts: np.ndarray, sigma: float = 2.5, floor: float = 0.1) -> np.ndarray:
    """Turn some people's fixations into a prediction for others."""
    p = blur(counts, sigma)
    p = p / p.sum() if p.sum() > 0 else np.full(p.shape, 1 / p.size)
    return (1 - floor) * p + floor / p.size


def score(p: np.ndarray, reference: np.ndarray, counts: np.ndarray) -> dict[str, float]:
    return {
        "auc": metrics.auc(p, counts),
        "nss": metrics.nss(p, counts),
        "cc": metrics.correlation(p, counts),
        "bits": metrics.bits(p, reference, counts),
    }


def score_people(design: Design, reference: np.ndarray) -> dict[str, float]:
    """Predict each person from everyone else: the realistic ceiling for any model."""
    results = []
    for person in np.unique(design.people):
        mine = design.people == person
        if mine.all():
            continue
        own = metrics.count_map(design.points[mine], reference.shape)
        rest = metrics.count_map(design.points[~mine], reference.shape)
        result = score(map_from_people(rest), reference, own)
        results.append((mine.sum(), result))
    weight = np.array([w for w, _ in results], dtype=float)
    return {
        k: float(np.average([r[k] for _, r in results], weights=weight))
        for k in ("auc", "nss", "bits")
    }


def fit(xs, counts, columns: np.ndarray, seeds: int, held_share: float = 0.1) -> Ensemble:
    """Train one network per seed, each holding back a different tenth of the designs."""
    flat = [x.reshape(-1, x.shape[-1])[:, columns] for x in xs]
    looks = [c.ravel().astype(np.float32) for c in counts]
    jobs = []
    for seed in range(seeds):
        order = np.random.default_rng(1000 + seed).permutation(len(flat))
        cut = round(held_share * len(flat))
        held, used = order[:cut], order[cut:]
        jobs.append((flat, looks, used, held, seed))
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_train_one, jobs))
    for seed, (_, loss) in enumerate(results, start=1):
        print(f"  network {seed}/{seeds}: held-back loss {loss:.4f}", flush=True)
    return Ensemble([net for net, _ in results], columns)


def _train_one(job) -> tuple[AttentionNet, float]:
    flat, looks, used, held, seed = job
    return train(
        [flat[i] for i in used],
        [looks[i] for i in used],
        [flat[i] for i in held],
        [looks[i] for i in held],
        seed=seed,
    )


def run(folder: Path, seeds: int = 4, report: Path | None = None) -> dict:
    designs = load(folder)
    with ProcessPoolExecutor() as pool:
        prepared = list(pool.map(_prepare, designs, chunksize=16))
    features = [p[0] for p in prepared]
    counts = [
        metrics.count_map(d.points, x.shape[:2]) for d, x in zip(designs, features, strict=True)
    ]
    training = [i for i, d in enumerate(designs) if d.split == "train"]
    testing = [i for i, d in enumerate(designs) if d.split == "test"]
    print(f"{len(training)} designs for training, {len(testing)} for testing", flush=True)

    train_x, train_counts = [features[i] for i in training], [counts[i] for i in training]
    print("position only (never sees the design)", flush=True)
    position = fit(train_x, train_counts, POSITION_ONLY, seeds)
    print("full model", flush=True)
    model = fit(train_x, train_counts, ALL, seeds)

    rows = []
    for i in testing:
        reference = position.predict(features[i])
        rows.append(
            {
                "name": designs[i].name,
                "kind": designs[i].kind,
                "centre": score(centre_guess(reference.shape), reference, counts[i]),
                "position": score(reference, reference, counts[i]),
                "model": score(model.predict(features[i]), reference, counts[i]),
                "people": score_people(designs[i], reference),
            }
        )

    summary = summarise(rows)
    summary["elements"] = element_check(
        [model.predict(features[i]) for i in testing], [counts[i] for i in testing]
    )
    clutter = {
        f"clutter_{kind}": np.array([prepared[i][1] for i in training if designs[i].kind == kind])
        for kind in sorted({d.kind for d in designs})
    }
    model.save(MODEL_FILE, **{k: v.astype(np.float32) for k, v in clutter.items()})
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"summary": summary, "designs": rows}, indent=1))
    return summary


def element_check(maps: list[np.ndarray], counts: list[np.ndarray], boxes: int = 20) -> dict:
    """Is the attention predicted for one *area* of a design right?

    Scoring a button relies on this. On each test design we draw random boxes and compare
    predicted with real shares of attention, then ask which of two boxes got more.
    """
    rng = np.random.default_rng(0)
    predicted, real, right, pairs = [], [], 0, 0
    for p, count in zip(maps, counts, strict=True):
        truth = count / count.sum()
        shares = []
        for _ in range(boxes):
            w, h = rng.uniform(0.15, 0.5), rng.uniform(0.08, 0.25)
            mask = box_mask((rng.uniform(0, 1 - w), rng.uniform(0, 1 - h), w, h), p.shape)
            shares.append(((p * mask).sum(), (truth * mask).sum()))
        predicted += [s[0] for s in shares]
        real += [s[1] for s in shares]
        for i in range(boxes):
            for j in range(i):
                if abs(shares[i][1] - shares[j][1]) > 0.05:  # skip near-ties
                    right += (shares[i][0] > shares[j][0]) == (shares[i][1] > shares[j][1])
                    pairs += 1
    return {
        "correlation": round(float(np.corrcoef(predicted, real)[0, 1]), 3),
        "picks the more looked-at box": round(right / pairs, 3),
        "pairs": pairs,
    }


def summarise(rows: list[dict]) -> dict:
    """Averages over test designs, with a bootstrap range for the model's improvement."""
    methods = ("centre", "position", "model", "people")

    def averages(subset: list[dict]) -> dict:
        return {
            m: {k: round(float(np.mean([r[m][k] for r in subset])), 3) for k in subset[0][m]}
            for m in methods
        }

    gain = np.array([r["model"]["nss"] - r["position"]["nss"] for r in rows])
    draws = np.random.default_rng(0).choice(gain, (10_000, len(gain))).mean(axis=1)
    kinds = sorted({r["kind"] for r in rows})
    return {
        "designs": len(rows),
        "all": averages(rows),
        "by_kind": {k: averages([r for r in rows if r["kind"] == k]) for k in kinds},
        "nss_gain_over_position": {
            "mean": round(float(gain.mean()), 3),
            "95% range": [round(float(q), 3) for q in np.quantile(draws, [0.025, 0.975])],
            "designs improved": round(float((gain > 0).mean()), 3),
        },
    }
