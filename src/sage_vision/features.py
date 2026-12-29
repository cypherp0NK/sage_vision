"""Turn a picture into numbers describing what might catch the eye at each place.

The picture is analysed at `4 * GRID` pixels on its longest side and summarised on a grid of
at most GRID x GRID cells. Each cell gets one row of FEATURES.
"""

import numpy as np
from PIL import Image

from .colour import to_lab

GRID = 64
CELL = 4

CONTENT = [
    "brightness contrast, fine",
    "brightness contrast, medium",
    "brightness contrast, coarse",
    "colour contrast, fine",
    "colour contrast, medium",
    "colour contrast, coarse",
    "vertical strokes, near",
    "vertical strokes, wide",
    "horizontal strokes, near",
    "horizontal strokes, wide",
    "variation, near",
    "variation, wide",
    "rare colour, near",
    "rare colour, wide",
    "differs from background, near",
    "differs from background, wide",
    "lightness",
    "green-red",
    "blue-yellow",
    "content above",
    "content to the left",
]
POSITION = ["x", "y", "x squared", "y squared", "x times y", "shape", "x times shape",
            "y times shape", "distance from centre"]
FEATURES = CONTENT + POSITION


def blur(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. Near the border, weights are rescaled to use only real pixels."""

    def kernel(n: int) -> np.ndarray:
        offsets = np.arange(n)[:, None] - np.arange(n)[None, :]
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        return weights / weights.sum(axis=1, keepdims=True)

    return kernel(channel.shape[0]) @ channel @ kernel(channel.shape[1]).T


def grid_shape(width: int, height: int) -> tuple[int, int]:
    """(rows, columns) of the grid for a picture of this size."""
    scale = GRID / max(width, height)
    return max(1, round(height * scale)), max(1, round(width * scale))


def to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=float) / 255.0


def shrink(image: Image.Image) -> np.ndarray:
    rows, cols = grid_shape(*image.size)
    return to_array(image.convert("RGB").resize((cols * CELL, rows * CELL), Image.BOX))


def cell_mean(channel: np.ndarray) -> np.ndarray:
    rows, cols = channel.shape[0] // CELL, channel.shape[1] // CELL
    return channel.reshape(rows, CELL, cols, CELL).mean(axis=(1, 3))


def colour_rarity(lab: np.ndarray, bins: int = 12) -> np.ndarray:
    """-log(share of the picture that has roughly this colour)."""
    low, high = np.array([0, -60, -60]), np.array([100, 60, 60])
    index = np.clip((lab - low) / (high - low) * bins, 0, bins - 1).astype(int)
    code = np.ravel_multi_index(np.moveaxis(index, -1, 0), (bins,) * 3)
    share = np.bincount(code.ravel(), minlength=bins**3) / code.size
    return -np.log(share[code])


def background_colour(lab: np.ndarray) -> np.ndarray:
    """The most common colour, averaged over the pixels close to it."""
    code = np.round(lab / 8).astype(int).reshape(-1, 3)
    values, inverse, counts = np.unique(code, axis=0, return_inverse=True, return_counts=True)
    return lab.reshape(-1, 3)[inverse.ravel() == counts.argmax()].mean(axis=0)


def content_features(image: Image.Image) -> np.ndarray:
    """Unscaled content features, shaped (rows, columns, len(CONTENT))."""
    lab = to_lab(shrink(image))
    light = lab[..., 0]
    maps = []

    # Centre-surround contrast: a spot stands out if it differs from its neighbourhood.
    # The retina does something very similar.
    for channels in ([0], [1, 2]):
        for sigma in (1.0, 3.0, 8.0):
            difference = [
                blur(lab[..., c], sigma) - blur(lab[..., c], 4 * sigma) for c in channels
            ]
            maps.append(np.sqrt(sum(d**2 for d in difference)))

    # Strokes: text is dense in light-dark changes, mostly left to right.
    across = np.abs(np.diff(light, axis=1, append=light[:, -1:]))
    down = np.abs(np.diff(light, axis=0, append=light[-1:]))
    for stroke in (across, down):
        maps += [blur(stroke, 3.0), blur(stroke, 10.0)]

    for sigma in (4.0, 12.0):
        variance = blur(light**2, sigma) - blur(light, sigma) ** 2
        maps.append(np.sqrt(np.maximum(variance, 0)))

    rarity = colour_rarity(lab)
    maps += [blur(rarity, 2.0), blur(rarity, 8.0)]

    from_background = np.linalg.norm(lab - background_colour(lab), axis=-1)
    maps += [blur(from_background, 2.0), blur(from_background, 8.0)]
    maps += [lab[..., 0], lab[..., 1], lab[..., 2]]
    maps = [cell_mean(m) for m in maps]

    # Reading order: how much of the content comes before this cell?
    ink = cell_mean(across + down) + 1e-6
    by_row = np.cumsum(ink.sum(axis=1)) / ink.sum()
    maps.append(np.repeat(by_row[:, None], ink.shape[1], axis=1))
    maps.append(np.cumsum(ink, axis=1) / ink.sum(axis=1, keepdims=True))
    return np.stack(maps, axis=-1)


def position_features(rows: int, cols: int) -> np.ndarray:
    y, x = np.meshgrid(
        (np.arange(rows) + 0.5) / rows * 2 - 1, (np.arange(cols) + 0.5) / cols * 2 - 1,
        indexing="ij",
    )
    shape = np.full_like(x, np.log(cols / rows))
    maps = [x, y, x**2, y**2, x * y, shape, x * shape, y * shape, np.hypot(x, y)]
    return np.stack(maps, axis=-1)


def extract(image: Image.Image) -> np.ndarray:
    """Model input, shaped (rows, columns, len(FEATURES)).

    Content features are standardised within the picture: what matters is standing out from
    the rest of *this* design. A tiny floor stops flat areas turning noise into signal.
    """
    content = content_features(image)
    mean, spread = content.mean(axis=(0, 1)), content.std(axis=(0, 1))
    content = np.where(spread > 1e-3, (content - mean) / np.maximum(spread, 1e-3), 0.0)
    content = np.clip(content, -5, 5)
    return np.concatenate([content, position_features(*content.shape[:2])], axis=-1)
