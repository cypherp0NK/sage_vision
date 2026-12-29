"""How busy is the design, compared with real ones of the same type?"""

import numpy as np
from PIL import Image

from .colour import to_lab
from .features import blur, colour_rarity, shrink

MEASURES = ["edges", "colour variety", "filled area"]


def clutter_measures(image: Image.Image) -> np.ndarray:
    """Three simple signs of clutter; higher means busier.

    edges           share of pixels sitting on a clear light-dark or colour change
    colour variety  entropy of the colours used, in nats
    filled area     share of the design with something going on nearby
    """
    lab = to_lab(shrink(image))
    dx = np.linalg.norm(np.diff(lab, axis=1, append=lab[:, -1:]), axis=-1)
    dy = np.linalg.norm(np.diff(lab, axis=0, append=lab[-1:]), axis=-1)
    edge = np.hypot(dx, dy)
    return np.array(
        [(edge > 10).mean(), colour_rarity(lab).mean(), (blur(edge, 4.0) > 2.0).mean()]
    )


def clutter_score(image: Image.Image, reference: np.ndarray) -> tuple[float, dict[str, float]]:
    """0-100: the average share of `reference` designs that are less busy than this one."""
    below = (reference < clutter_measures(image)).mean(axis=0) * 100
    return float(below.mean()), dict(zip(MEASURES, map(float, below), strict=True))
