"""Colour maths: brightness, perceptual difference, contrast and colour blindness.

Images are float arrays shaped (height, width, 3) holding sRGB values from 0 to 1.
"""

import numpy as np

RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
WHITE = RGB_TO_XYZ.sum(axis=1)

# Machado, Oliveira & Fernandes (2009), severity 1.0. Applied to linear RGB.
COLOUR_BLINDNESS = {
    "protanopia": np.array(  # no red cones
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(  # no green cones
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "tritanopia": np.array(  # no blue cones
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
}


def to_linear(srgb: np.ndarray) -> np.ndarray:
    """Undo the sRGB curve, giving values proportional to physical light."""
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def to_lab(srgb: np.ndarray) -> np.ndarray:
    """CIELAB: distances between colours roughly match how different they look."""
    xyz = to_linear(srgb) @ RGB_TO_XYZ.T / WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def contrast_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """WCAG 2 contrast ratio between two sRGB colours, from 1 (same) to 21 (black on white)."""
    luminance = to_linear(np.stack([a, b])) @ RGB_TO_XYZ[1]
    return float((luminance.max() + 0.05) / (luminance.min() + 0.05))


def simulate_colour_blindness(srgb: np.ndarray, kind: str) -> np.ndarray:
    """How the image looks to someone missing one type of cone."""
    return to_srgb(to_linear(srgb) @ COLOUR_BLINDNESS[kind].T)
