"""A tiny local web app built on Python's own HTTP server.

It only listens on this computer, and pictures are analysed in memory and never stored.
"""

import base64
import binascii
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .analysis import NAMES, analyse, as_colour_blind, compare, data_url, heatmap, to_dict
from .data import flatten

PAGE = Path(__file__).with_name("app.html")
MAX_REQUEST = 60 << 20
MAX_PIXELS = 40_000_000


def read_design(item: dict) -> tuple[Image.Image, tuple | None]:
    if not isinstance(item, dict):
        raise ValueError("each design must include an image")
    try:
        raw = base64.b64decode(item["image"].split(",", 1)[-1], validate=True)
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("that picture is too large (over 40 megapixels)")
        image = flatten(image)
    except (KeyError, AttributeError, binascii.Error, UnidentifiedImageError, OSError) as error:
        raise ValueError("that file could not be read as a picture") from error
    box = item.get("box")
    if box is not None:
        if not (isinstance(box, list) and len(box) == 4):
            raise ValueError("the box must be four numbers")
        box = tuple(float(v) for v in box)
    return image, box


def handle(request: dict) -> dict:
    """Analyse one or two designs. Returns results with the pictures embedded."""
    designs = request.get("designs") if isinstance(request, dict) else None
    if not isinstance(designs, list) or len(designs) not in (1, 2):
        raise ValueError("send one or two designs")
    kind, ratio = request.get("kind") or None, float(request.get("pixel_ratio") or 1)
    reports, results = [], []
    for item in designs:
        image, box = read_design(item)
        report = analyse(image, box, kind, ratio)
        pictures = {"heatmap": data_url(heatmap(image, report.attention))}
        for blindness in NAMES:
            pictures[blindness] = data_url(as_colour_blind(image, blindness))
        reports.append(report)
        results.append({**to_dict(report), "pictures": pictures})
    return {"designs": results, "comparison": compare(*reports) if len(reports) == 2 else None}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.path != "/analyse" or length > MAX_REQUEST:
            self.close_connection = True
            self._send(413 if length > MAX_REQUEST else 404, b"{}", "application/json")
            return
        try:
            status, reply = 200, handle(json.loads(self.rfile.read(length)))
        except (ValueError, TypeError) as error:
            status, reply = 400, {"error": str(error)}
        self._send(status, json.dumps(reply).encode(), "application/json")

    def log_message(self, *_) -> None:
        pass


def serve(port: int) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Open http://127.0.0.1:{server.server_port} in your browser. Ctrl+C stops it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
