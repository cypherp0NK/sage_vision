"""Download and prepare the UEyes eye-tracking recordings.

UEyes (Jiang et al., CHI 2023, CC BY 4.0) recorded 62 people looking at 1,980 designs. The
archive is 12.9 GB, but most of that is pre-rendered pictures we do not need. The server
supports range requests, so we read the zip's index and fetch only the images and gaze logs.
"""

import csv
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

RECORD = "https://zenodo.org/api/records/8010312"
SCREEN = (1920, 1200)  # the monitor used in the study
STORED_SIDE = 768  # longest side of the images we keep


class RemoteFile(io.RawIOBase):
    """A read-only file on a web server, fetched in blocks a little ahead of the reader."""

    def __init__(self, url: str, size: int, block: int = 8 << 20, ahead: int = 3):
        self.url, self.size, self.block, self.ahead = url, size, block, ahead
        self.position = 0
        self.blocks: dict[int, Future] = {}
        self.pool = ThreadPoolExecutor(ahead)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + {0: 0, 1: self.position, 2: self.size}[whence]
        return self.position

    def _fetch(self, index: int) -> bytes:
        """Contents of one block, while the next few start downloading."""
        last = (self.size - 1) // self.block
        for i in range(index, min(index + self.ahead, last) + 1):
            if i not in self.blocks:
                self.blocks[i] = self.pool.submit(self._request, i)
        for i in [i for i in self.blocks if not index - 1 <= i <= index + self.ahead]:
            self.blocks.pop(i).cancel()
        return self.blocks[index].result()

    def _request(self, index: int) -> bytes:
        start = index * self.block
        end = min(start + self.block, self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206:
                        raise RuntimeError("server does not support partial downloads")
                    data = response.read()
                    if len(data) == end - start + 1:
                        return data
            except OSError:
                if attempt == 3:
                    raise
            time.sleep(5 * (attempt + 1))
        raise OSError(f"could not download block {index}")

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        index, start = divmod(self.position, self.block)
        chunk = self._fetch(index)[start : start + len(buffer)]
        buffer[: len(chunk)] = chunk
        self.position += len(chunk)
        return len(chunk)


def screen_to_image(x, y, width: int, height: int):
    """Convert gaze from screen fractions to image fractions.

    Each design was shown centred and scaled to fit the screen, with empty bars at the sides
    or at the top and bottom. Points on the bars land outside 0-1.
    """
    scale = min(SCREEN[0] / width, SCREEN[1] / height)
    shown_w, shown_h = width * scale / SCREEN[0], height * scale / SCREEN[1]
    return (x - (1 - shown_w) / 2) / shown_w, (y - (1 - shown_h) / 2) / shown_h


def parse_log(text: str) -> list[tuple[str, float, float, float, float]]:
    """Valid fixations as (image stem, screen x, screen y, start, duration).

    FPOG is the average position over a fixation. The logs also hold BPOG, a single raw
    sample, which is what the published UEyes maps plot. The average is less noisy.
    """
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if row["FPOGV"] != "1" or not row["MEDIA_NAME"]:
            continue
        stem = row["MEDIA_NAME"].rsplit(".", 1)[0]
        rows.append((stem, *(float(row[k]) for k in ("FPOGX", "FPOGY", "FPOGS", "FPOGD"))))
    return rows


def download(folder: Path) -> None:
    """Write small images, `images.csv` and `fixations.csv` into `folder`."""
    (folder / "images").mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD, timeout=60) as response:
        archive = max(json.load(response)["files"], key=lambda f: f["size"])
    # BufferedReader joins up reads that cross a block boundary.
    remote = io.BufferedReader(RemoteFile(archive["links"]["self"], archive["size"]), 1 << 20)
    with zipfile.ZipFile(remote) as z:
        wanted = [i for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
        wanted.sort(key=lambda i: i.header_offset)

        table = next(i for i in wanted if i.filename.endswith("image_types.csv"))
        text = z.read(table).decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text), delimiter=";" if ";" in text else ",")
        kinds = {
            r["Image Name"].rsplit(".", 1)[0]: (r["Category"], r["Train/Test"]) for r in reader
        }

        # Original sizes are logged as we go, so an interrupted download can carry on.
        progress = folder / "sizes.csv"
        sizes = {}
        if progress.exists():
            with open(progress) as f:
                sizes = {stem: (int(w), int(h)) for stem, w, h in csv.reader(f)}
        for item in (i for i in wanted if "/images/" in i.filename):
            stem = Path(item.filename).stem
            if stem not in kinds or stem in sizes:
                continue
            path = folder / "images" / f"{stem}.jpg"
            image = Image.open(io.BytesIO(z.read(item)))
            sizes[stem] = image.size
            image = flatten(image)
            image.thumbnail((STORED_SIDE, STORED_SIDE), Image.LANCZOS)
            image.save(path, quality=92)
            with open(progress, "a", newline="") as f:
                csv.writer(f).writerow([stem, *sizes[stem]])
            if len(sizes) % 200 == 0:
                print(f"{len(sizes)} images", flush=True)

        with open(folder / "images.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "kind", "split", "width", "height"])
            for stem, size in sorted(sizes.items()):
                kind, split = kinds[stem]
                writer.writerow([stem, kind, split.lower(), *size])

        with open(folder / "fixations.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "person", "x", "y", "start", "duration"])
            for item in (i for i in wanted if i.filename.endswith("_fixations.csv")):
                person = Path(item.filename).name.split("_")[1].lower()
                for stem, sx, sy, start, duration in parse_log(z.read(item).decode("utf-8-sig")):
                    if stem not in sizes:
                        continue
                    x, y = screen_to_image(sx, sy, *sizes[stem])
                    if 0 <= x < 1 and 0 <= y < 1:
                        place = [f"{x:.5f}", f"{y:.5f}"]
                        writer.writerow([stem, person, *place, f"{start:.3f}", f"{duration:.3f}"])


def flatten(image: Image.Image) -> Image.Image:
    """RGB version of any picture, with transparent areas shown on white."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return image.convert("RGB")


@dataclass
class Design:
    """One design from the dataset and everyone's early fixations on it."""

    name: str
    kind: str
    split: str
    path: Path
    points: np.ndarray  # (n, 2): x and y as fractions of the image
    people: np.ndarray  # (n,): who made each fixation


def load(folder: Path, seconds: float = 3.0) -> list[Design]:
    """Designs with the fixations that began within the first `seconds`.

    A fixation already under way when the design appeared (start = 0) says nothing about the
    design, so it is dropped.
    """
    fixations: dict[str, list[tuple[float, float, str]]] = {}
    with open(folder / "fixations.csv") as f:
        for row in csv.DictReader(f):
            if 0 < float(row["start"]) < seconds:
                point = (float(row["x"]), float(row["y"]), row["person"])
                fixations.setdefault(row["image"], []).append(point)
    designs = []
    with open(folder / "images.csv") as f:
        for row in csv.DictReader(f):
            found = fixations.get(row["image"], [])
            if found:
                designs.append(
                    Design(
                        row["image"],
                        row["kind"],
                        row["split"],
                        folder / "images" / f"{row['image']}.jpg",
                        np.array([p[:2] for p in found]),
                        np.array([p[2] for p in found]),
                    )
                )
    return designs
