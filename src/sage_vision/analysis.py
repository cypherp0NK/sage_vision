"""Bring every check together into one report, and compare two designs."""

import base64
import io
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image

from .clutter import clutter_score
from .colour import COLOUR_BLINDNESS, simulate_colour_blindness, to_lab
from .features import extract
from .model import MODEL_FILE, Ensemble
from .text import TextLine, find_text

KINDS = ("poster", "web", "desktop", "mobile")
Box = tuple[float, float, float, float]  # x, y, width, height as fractions of the picture

NAMES = {
    "protanopia": "red-blind",
    "deuteranopia": "green-blind",
    "tritanopia": "blue-blind",
}


@dataclass
class Report:
    size: tuple[int, int]
    attention: np.ndarray  # probability map, sums to 1
    first_looks: list[tuple[float, float, float]]  # x, y, share of attention nearby
    clutter: float  # 0-100, compared with real designs
    clutter_parts: dict[str, float]
    lines: list[TextLine]
    lost_pairs: list[tuple[str, np.ndarray, np.ndarray]]  # type, colour 1, colour 2
    focus: dict[str, float] | None = None
    suggestions: list[str] = field(default_factory=list)

    @property
    def readable_share(self) -> float | None:
        """Share of detected lines with enough contrast, or None if no text was found."""
        return float(np.mean([t.passes for t in self.lines])) if self.lines else None


@lru_cache
def _model() -> tuple[Ensemble, dict[str, np.ndarray]]:
    with np.load(MODEL_FILE) as f:
        clutter = {k: f[f"clutter_{k}"] for k in KINDS}
    return Ensemble.load(), clutter


def first_looks(p: np.ndarray, count: int = 4) -> list[tuple[float, float, float]]:
    """The strongest separate spots, each with the attention falling close to it."""
    rows, cols = p.shape
    y, x = np.mgrid[:rows, :cols]
    left = p.copy()
    radius = 0.1 * max(rows, cols)
    spots = []
    for _ in range(count):
        r, c = np.unravel_index(left.argmax(), left.shape)
        near = np.hypot(y - r, x - c) <= radius
        spots.append(((c + 0.5) / cols, (r + 0.5) / rows, float(left[near].sum())))
        left[near] = 0
        if left.max() < 0.25 * p.max():
            break
    return spots


def box_mask(box: Box, shape: tuple[int, int]) -> np.ndarray:
    """How much of each grid cell lies inside the box, from 0 to 1."""
    rows, cols = shape

    def cover(start: float, length: float, n: int) -> np.ndarray:
        cells = np.arange(n)
        return np.clip(np.minimum(cells + 1, (start + length) * n) - np.maximum(cells, start * n),
                       0, 1)

    return np.outer(cover(box[1], box[3], rows), cover(box[0], box[2], cols))


def measure_focus(image: Image.Image, p: np.ndarray, box: Box) -> dict[str, float]:
    """How well the marked element stands out."""
    x, y, w, h = box
    if not (w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= 1.0001 and y + h <= 1.0001):
        raise ValueError("the box must lie inside the picture and have a size")
    share, area = float((p * box_mask(box, p.shape)).sum()), w * h
    # Colour difference between the element and a ring around it.
    size = 256
    lab = to_lab(np.asarray(image.convert("RGB").resize((size, size), Image.BOX)) / 255.0)
    inside = box_mask(box, (size, size)) > 0.5
    ring_x, ring_y = max(0.0, x - 0.03), max(0.0, y - 0.03)
    ring = (ring_x, ring_y, min(1.0, x + w + 0.03) - ring_x, min(1.0, y + h + 0.03) - ring_y)
    around = (box_mask(ring, (size, size)) > 0.5) & ~inside
    difference = 0.0
    if inside.any() and around.any():
        difference = float(
            np.linalg.norm(np.median(lab[inside], axis=0) - np.median(lab[around], axis=0))
        )
    return {
        "attention": share,
        "area": area,
        "pull": share / area,  # 1 = no more attention than its size would get by chance
        "colour_difference": difference,
    }


def lost_colour_pairs(image: Image.Image) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Main colours that are clearly different normally but nearly the same when colour-blind."""
    small = image.convert("RGB")
    small.thumbnail((300, 300))
    quantised = small.quantize(12, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    used = np.bincount(np.asarray(quantised).ravel(), minlength=256)
    palette = np.array(quantised.getpalette(), dtype=float).reshape(-1, 3) / 255.0
    colours = palette[[i for i in range(len(palette)) if used[i] >= 0.005 * used.sum()]]
    lost = []
    normal = to_lab(colours)
    for kind in COLOUR_BLINDNESS:
        seen = to_lab(simulate_colour_blindness(colours, kind))
        worst = None
        for i in range(len(colours)):
            for j in range(i):
                before = np.linalg.norm(normal[i] - normal[j])
                after = np.linalg.norm(seen[i] - seen[j])
                if before > 30 and after < 10 and (worst is None or before > worst[0]):
                    worst = (before, i, j)
        if worst:
            lost.append((kind, colours[worst[1]], colours[worst[2]]))
    return lost


def as_hex(colour: np.ndarray) -> str:
    return "#" + "".join(f"{round(float(c) * 255):02x}" for c in colour)


def where(x: float, y: float) -> str:
    """Rough position in words, e.g. 'top left'."""
    row = ("top", "middle", "bottom")[min(int(y * 3), 2)]
    col = ("left", "centre", "right")[min(int(x * 3), 2)]
    return "the centre" if (row, col) == ("middle", "centre") else f"the {row} {col}"


def suggest(report: Report) -> list[str]:
    """Plain-language advice. Each item says which measurement it comes from."""
    advice = []
    focus = report.focus
    if focus:
        x, y, _ = report.first_looks[0]
        if focus["pull"] < 1:
            advice.append(
                f"Your main element gets {focus['attention']:.1%} of predicted attention on "
                f"{focus['area']:.1%} of the space, less than its size alone would earn. Eyes are "
                f"expected to go to {where(x, y)} first; move it closer or tone that area down."
            )
        elif focus["pull"] < 1.5:
            advice.append(
                "Your main element attracts only slightly more attention than its size alone "
                "would earn. Making it larger or giving it more empty space may help."
            )
        if focus["colour_difference"] < 20:
            advice.append(
                "Your main element is close in colour to what surrounds it. A colour used "
                "nowhere else on the design would separate it."
            )
    failing = sorted((t for t in report.lines if not t.passes), key=lambda t: t.contrast)
    if failing:
        worst = failing[0]
        cx, cy = worst.box[0] + worst.box[2] / 2, worst.box[1] + worst.box[3] / 2
        advice.append(
            f"{len(failing)} of {len(report.lines)} text lines found may be hard to read. The "
            f"weakest is near {where(cx, cy)}: {as_hex(worst.text)} on "
            f"{as_hex(worst.background)} has contrast {worst.contrast:.1f}, and "
            f"{worst.needed:g} is the usual minimum."
        )
    for kind, a, b in report.lost_pairs:
        advice.append(
            f"{as_hex(a)} and {as_hex(b)} look almost the same to {NAMES[kind]} viewers "
            f"({kind}). If the difference carries meaning, add a label, icon or pattern."
        )
    if report.clutter >= 75:
        busiest = max(report.clutter_parts, key=report.clutter_parts.get)
        tips = {
            "edges": "Fewer small elements, borders and textures would calm it.",
            "colour variety": "A smaller set of colours would calm it.",
            "filled area": "More empty space would calm it.",
        }
        advice.append(
            f"This is busier than {report.clutter:.0f}% of comparable designs, mostly because of "
            f"{busiest}. {tips[busiest]}"
        )
    return advice or ["No problems stood out in these checks. Test it with real people next."]


def analyse(
    image: Image.Image, box: Box | None = None, kind: str | None = None, pixel_ratio: float = 1.0
) -> Report:
    """Run every check. `kind` picks which real designs to compare clutter with."""
    if min(image.size) < 32:
        raise ValueError("the picture is too small to analyse (at least 32 x 32 pixels)")
    if max(image.size) > 8 * min(image.size):
        raise ValueError("the picture is too long and thin; crop it to about one screen")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    model, clutter = _model()
    attention = model.predict(extract(image))
    reference = clutter[kind] if kind else np.concatenate(list(clutter.values()))
    busy, parts = clutter_score(image, reference)
    report = Report(
        size=image.size,
        attention=attention,
        first_looks=first_looks(attention),
        clutter=busy,
        clutter_parts=parts,
        lines=find_text(image, pixel_ratio),
        lost_pairs=lost_colour_pairs(image),
        focus=measure_focus(image, attention, box) if box else None,
    )
    report.suggestions = suggest(report)
    return report


def compare(a: Report, b: Report) -> list[dict[str, str]]:
    """Measure-by-measure comparison. Small differences count as a tie."""
    rows = []

    def add(name: str, x: float | None, y: float | None, form: str, margin: float, high: bool):
        if x is None or y is None:
            return
        better = "tie"
        if abs(x - y) >= margin:
            better = "A" if (x > y) == high else "B"
        rows.append(
            {"measure": name, "a": form.format(x), "b": form.format(y), "better": better}
        )

    if a.focus and b.focus:
        add("Attention on main element", a.focus["attention"], b.focus["attention"],
            "{:.1%}", 0.01, True)
        add("Pull for its size", a.focus["pull"], b.focus["pull"], "{:.1f}x", 0.2, True)
    add("Text lines with enough contrast", a.readable_share, b.readable_share, "{:.0%}", 0.05, True)
    add("Colour pairs lost to colour blindness", len(a.lost_pairs), len(b.lost_pairs),
        "{:.0f}", 1, False)
    add("Busier than", a.clutter, b.clutter, "{:.0f}% of designs", 5, False)
    return rows


# --- pictures -------------------------------------------------------------------------------

HEAT = np.array([[40, 30, 120], [160, 40, 140], [235, 90, 70], [253, 190, 70], [255, 250, 190]])


def heatmap(image: Image.Image, p: np.ndarray, side: int = 1000) -> Image.Image:
    """The design with predicted attention painted on top."""
    base = image.convert("RGB")
    base.thumbnail((side, side))
    level = np.asarray(
        Image.fromarray((p / p.max()).astype(np.float32)).resize(base.size, Image.BICUBIC)
    )
    level = np.clip(level, 0, 1) ** 0.8
    stops = np.linspace(0, 1, len(HEAT))
    colour = np.stack([np.interp(level, stops, HEAT[:, c]) for c in range(3)], axis=-1)
    alpha = np.clip(level * 1.6, 0, 0.72)[..., None]
    dimmed = np.asarray(base, dtype=float) * 0.85
    return Image.fromarray((dimmed * (1 - alpha) + colour * alpha).round().astype(np.uint8))


def as_colour_blind(image: Image.Image, kind: str, side: int = 1000) -> Image.Image:
    small = image.convert("RGB")
    small.thumbnail((side, side))
    seen = simulate_colour_blindness(np.asarray(small) / 255.0, kind)
    return Image.fromarray((seen * 255).round().astype(np.uint8))


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def to_dict(report: Report) -> dict:
    """Everything except the pictures, ready for JSON."""
    lines = []
    for t in report.lines:
        kind, worst = t.worst_contrast()
        lines.append(
            {
                "box": [round(v, 4) for v in t.box],
                "text": as_hex(t.text),
                "background": as_hex(t.background),
                "contrast": round(t.contrast, 2),
                "needed": t.needed,
                "passes": t.passes,
                "worst_colour_blind": {"type": kind, "contrast": round(worst, 2)},
            }
        )
    return {
        "size": report.size,
        "first_looks": [[round(v, 3) for v in spot] for spot in report.first_looks],
        "clutter": round(report.clutter),
        "clutter_parts": {k: round(v) for k, v in report.clutter_parts.items()},
        "readable_share": report.readable_share,
        "lines": lines,
        "lost_pairs": [
            {"type": k, "colours": [as_hex(a), as_hex(b)]} for k, a, b in report.lost_pairs
        ],
        "focus": report.focus,
        "suggestions": report.suggestions,
    }
