"""Find lines of text in a picture and measure their contrast.

This is a classic stroke-based detector, not OCR: it looks for rows of dense, evenly spaced
edges in two clear colours. It misses some text and can mistake patterns for text, so its
results are things to check, not a verdict.
"""

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from .colour import COLOUR_BLINDNESS, contrast_ratio, simulate_colour_blindness, to_lab

WORK_SIDE = 1200  # larger pictures are shrunk to this before searching


@dataclass
class TextLine:
    """A detected line. The box is x, y, width, height as fractions of the picture."""

    box: tuple[float, float, float, float]
    height_px: float  # in pixels of the original picture
    text: np.ndarray  # sRGB, 0-1
    background: np.ndarray
    contrast: float
    needed: float

    @property
    def passes(self) -> bool:
        return self.contrast >= self.needed

    def contrast_for(self, kind: str) -> float:
        pair = np.stack([self.text, self.background])[None]
        return contrast_ratio(*simulate_colour_blindness(pair, kind)[0])

    def worst_contrast(self) -> tuple[str, float]:
        """The type of colour blindness for which this line is hardest to read."""
        return min(((k, self.contrast_for(k)) for k in COLOUR_BLINDNESS), key=lambda p: p[1])


def connected_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1) of touching True pixels, including diagonals.

    Works on horizontal runs of pixels rather than single ones, joining runs that touch in
    neighbouring rows with a union-find structure.
    """
    padded = np.pad(mask, ((0, 0), (1, 1))).astype(np.int8)
    step = np.diff(padded, axis=1)
    rows, starts = np.nonzero(step == 1)
    _, ends = np.nonzero(step == -1)
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
    starts_l, ends_l = starts.tolist(), ends.tolist()
    for row in range(1, mask.shape[0]):
        i, j = first[row - 1], first[row]
        while i < first[row] and j < first[row + 1]:
            if starts_l[i] <= ends_l[j] and starts_l[j] <= ends_l[i]:
                parent[find(j)] = find(i)
            if ends_l[i] < ends_l[j]:
                i += 1
            else:
                j += 1
    if not parent:
        return []
    _, group = np.unique([find(i) for i in range(len(parent))], return_inverse=True)
    n = group.max() + 1
    x0, y0 = np.full(n, mask.shape[1]), np.full(n, mask.shape[0])
    x1, y1 = np.zeros(n, int), np.zeros(n, int)
    np.minimum.at(x0, group, starts)
    np.minimum.at(y0, group, rows)
    np.maximum.at(x1, group, ends)
    np.maximum.at(y1, group, rows + 1)
    return list(zip(x0.tolist(), y0.tolist(), x1.tolist(), y1.tolist(), strict=True))


def close_gaps(mask: np.ndarray, gap: int) -> np.ndarray:
    """Fill horizontal gaps of up to `gap` pixels, joining letters into lines."""
    n = mask.shape[1]
    columns = np.arange(n)
    left = np.maximum.accumulate(np.where(mask, columns, -(10**6)), axis=1)
    right = np.minimum.accumulate(np.where(mask, columns, 10**6)[:, ::-1], axis=1)[:, ::-1]
    return right - left <= gap + 1


def split_two_colours(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(text colour, background colour, how two-toned the patch is), or None."""
    lab = to_lab(rgb)
    pixels = lab.reshape(-1, 3)
    centred = pixels - pixels.mean(axis=0)
    # The main direction of colour change runs from the background to the text.
    _, vectors = np.linalg.eigh(centred.T @ centred)
    position = centred @ vectors[:, -1]
    total = float((centred**2).sum())
    if total / len(pixels) < 4:
        return None

    # Otsu's method: the split that makes the two groups as separate as possible.
    order = np.sort(position)
    n = np.arange(1, len(order))
    left_sum = np.cumsum(order)[:-1]
    between = left_sum**2 / n + (order.sum() - left_sum) ** 2 / (len(order) - n)
    k = int(between.argmax())
    high = position > (order[k] + order[k + 1]) / 2
    clarity = float(between[k]) / total

    # The background is whichever group fills most of the patch's border.
    border = np.ones(lab.shape[:2], bool)
    border[1:-1, 1:-1] = False
    if high[border.ravel()].mean() > 0.5:
        high = ~high
    if not 0.03 < high.mean() < 0.65:
        return None
    flat = rgb.reshape(-1, 3)
    background = np.median(flat[~high], axis=0)
    # Smoothed letter edges blend into the background, so use the most text-like pixels.
    distance = np.linalg.norm(lab.reshape(-1, 3) - to_lab(background), axis=1)
    core = high & (distance >= np.quantile(distance[high], 0.7))
    return np.median(flat[core], axis=0), background, clarity


def find_text(image: Image.Image, pixel_ratio: float = 1.0) -> list[TextLine]:
    """Detected lines, top to bottom.

    `pixel_ratio` is picture pixels per CSS pixel: 1 for most desktop screenshots, 2 or 3
    for phones. It decides which lines count as large text, which may have less contrast.
    """
    image = image.convert("RGB")
    width, height = image.size
    base = min(1.0, WORK_SIDE / max(width, height))
    found: list[tuple[float, TextLine]] = []
    for shrink in (1.0, 0.5, 0.25):  # large text looks like small text once shrunk
        w, h = round(width * base * shrink), round(height * base * shrink)
        if min(w, h) < 12:
            continue
        rgb = np.asarray(image.resize((w, h), Image.LANCZOS), dtype=float) / 255.0
        lab = to_lab(rgb)
        edge = np.zeros((h, w), bool)
        across = np.linalg.norm(np.diff(lab, axis=1), axis=-1) > 9
        down = np.linalg.norm(np.diff(lab, axis=0), axis=-1) > 9
        edge[:, 1:] |= across
        edge[1:] |= down
        for x0, y0, x1, y1 in connected_boxes(close_gaps(edge, 7)):
            bw, bh = x1 - x0, y1 - y0
            if not 6 <= bh <= 30 or bw < 1.3 * bh:
                continue
            patch = edge[y0:y1, x0:x1]
            if not 0.2 <= patch.mean() <= 0.9:
                continue
            middle = patch[bh // 4 : max(bh // 4 + 1, 3 * bh // 4)]
            strokes = np.maximum(np.diff(middle.astype(np.int8), axis=1), 0).sum(axis=1).mean()
            if strokes < 2 or not 0.6 <= strokes * bh / bw <= 6:
                continue
            pad_y, pad_x = 1, 2
            area = rgb[max(0, y0 - pad_y) : y1 + pad_y, max(0, x0 - pad_x) : x1 + pad_x]
            colours = split_two_colours(area)
            if colours is None or colours[2] < 0.72:
                continue
            clarity = colours[2]
            # Shrinking washes out thin strokes, so read the colours at full resolution.
            crop = (
                max(0, (x0 - pad_x) * width // w),
                max(0, (y0 - pad_y) * height // h),
                min(width, -(-(x1 + pad_x) * width // w)),
                min(height, -(-(y1 + pad_y) * height // h)),
            )
            full = np.asarray(image.crop(crop), dtype=float) / 255.0
            text, background, _ = split_two_colours(full) or colours
            original_height = bh / (base * shrink)
            # A line's visible height is roughly 80% of its font size.
            large = original_height / 0.8 / pixel_ratio >= 24
            box = (x0 / w, y0 / h, bw / w, bh / h)
            ratio = contrast_ratio(text, background)
            line = TextLine(box, original_height, text, background, ratio, 3.0 if large else 4.5)
            found.append((clarity, line))

    kept: list[TextLine] = []
    for _, line in sorted(found, key=lambda f: -f[0]):
        if all(overlap(line.box, other.box) < 0.4 for other in kept):
            kept.append(line)
    return join_words(kept, width / height)


def join_words(lines: list[TextLine], aspect: float) -> list[TextLine]:
    """Merge neighbouring words of one line: same row, height and colours, small gap."""
    joined: list[TextLine] = []
    for line in sorted(lines, key=lambda t: t.box[0]):
        x, y, w, h = line.box
        for i, other in enumerate(joined):
            ox, oy, ow, oh = other.box
            shared = min(y + h, oy + oh) - max(y, oy)
            gap = (x - (ox + ow)) * aspect  # in units of the picture's height
            same_colours = (
                np.abs(line.text - other.text).max() < 0.1
                and np.abs(line.background - other.background).max() < 0.1
            )
            if shared > 0.6 * max(h, oh) and gap < max(h, oh) and same_colours:
                top, end = min(y, oy), max(x + w, ox + ow)
                box = (ox, top, end - ox, max(y + h, oy + oh) - top)
                joined[i] = replace(other, box=box, height_px=max(line.height_px, other.height_px),
                                    contrast=min(line.contrast, other.contrast),
                                    needed=min(line.needed, other.needed))
                break
        else:
            joined.append(line)
    return sorted(joined, key=lambda t: (t.box[1], t.box[0]))


def overlap(a, b) -> float:
    """Shared area as a fraction of the smaller box."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / min(a[2] * a[3], b[2] * b[3])
