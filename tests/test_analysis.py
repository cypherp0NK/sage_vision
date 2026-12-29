import base64
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from sage_vision.analysis import (
    Report,
    analyse,
    box_mask,
    compare,
    first_looks,
    lost_colour_pairs,
)
from sage_vision.cli import main
from sage_vision.server import Handler

EXAMPLES = Path(__file__).parent.parent / "examples"
BUTTON = (0.1, 0.7, 0.3, 0.14)


def poster(button: str = "#d9480f", text: str = "#222222") -> Image.Image:
    image = Image.new("RGB", (800, 600), "#f7f4ec")
    draw = ImageDraw.Draw(image)
    draw.text((80, 90), "Summer concert", fill=text, font=ImageFont.load_default(size=64))
    draw.text((80, 200), "Saturday 12 July, city park", fill=text,
              font=ImageFont.load_default(size=22))
    draw.rectangle([80, 420, 320, 504], fill=button)
    return image


def test_box_mask_counts_partial_cells():
    assert box_mask((0, 0, 1, 1), (5, 7)).sum() == pytest.approx(35)
    assert box_mask((0.25, 0.25, 0.5, 0.5), (6, 6)).sum() == pytest.approx(9)


def test_first_looks_finds_separate_peaks():
    p = np.zeros((40, 40))
    p[5, 5], p[30, 35] = 0.6, 0.4
    spots = first_looks(p)
    assert [round(s[2], 1) for s in spots] == [0.6, 0.4]
    assert spots[0][:2] == pytest.approx((5.5 / 40, 5.5 / 40))


def test_report_on_a_simple_poster():
    report = analyse(poster(), BUTTON, "poster")
    assert report.attention.sum() == pytest.approx(1)
    assert len(report.lines) == 2 and report.readable_share == 1
    assert report.focus["area"] == pytest.approx(0.042)
    assert 0 <= report.clutter < 50


def test_a_button_that_blends_in_is_noticed():
    strong, weak = analyse(poster(), BUTTON), analyse(poster(button="#efeadc"), BUTTON)
    assert strong.focus["attention"] > weak.focus["attention"]
    assert any("close in colour" in s for s in weak.suggestions)
    assert not any("close in colour" in s for s in strong.suggestions)


def test_the_clearer_example_poster_wins():
    def load(name: str, box: tuple) -> Report:
        with Image.open(EXAMPLES / name) as image:
            w, h = image.size
            return analyse(image, (box[0] / w, box[1] / h, box[2] / w, box[3] / h))

    a = load("poster_a.png", (52, 842, 210, 56))
    b = load("poster_b.png", (52, 430, 330, 92))
    better = {r["measure"]: r["better"] for r in compare(a, b)}
    assert better["Attention on main element"] == "B"
    assert better["Pull for its size"] == "B"
    assert better["Text lines with enough contrast"] == "B"


def test_pale_text_is_reported():
    report = analyse(poster(text="#cfcabd"))
    assert report.readable_share == 0
    assert any("hard to read" in s for s in report.suggestions)


def test_colours_lost_to_colour_blindness():
    image = Image.new("RGB", (200, 100), "#b05a2c")
    image.paste("#6e7a2a", (100, 0, 200, 100))
    assert "deuteranopia" in [kind for kind, _, _ in lost_colour_pairs(image)]
    image.paste("#ffffff", (100, 0, 200, 100))
    assert lost_colour_pairs(image) == []


@pytest.mark.parametrize("box", [(0.9, 0.9, 0.5, 0.5), (0.1, 0.1, 0, 0.2)])
def test_impossible_boxes_are_rejected(box):
    with pytest.raises(ValueError, match="box"):
        analyse(poster(), box)


def test_command_line_writes_files(tmp_path, capsys):
    path = tmp_path / "poster.png"
    poster().save(path)
    main(["check", str(path), "--box", "80,420,240,84", "--out", str(tmp_path)])
    assert "Main element" in capsys.readouterr().out
    assert Image.open(tmp_path / "poster_heatmap.png").size == (800, 600)
    assert json.loads((tmp_path / "poster_report.json").read_text())["suggestions"]


@pytest.fixture
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def post(url: str, body: dict):
    request = urllib.request.Request(url + "/analyse", json.dumps(body).encode())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return json.load(opener.open(request, timeout=30))


def test_web_app_compares_two_designs(url):
    buffer = io.BytesIO()
    poster().save(buffer, "PNG")
    picture = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    reply = post(url, {"designs": [{"image": picture, "box": BUTTON}, {"image": picture}]})
    assert len(reply["designs"]) == 2 and reply["comparison"]
    assert reply["designs"][0]["pictures"]["heatmap"].startswith("data:image/jpeg")


@pytest.mark.parametrize("body", [{}, {"designs": [{"image": "nonsense"}]}, {"designs": [3]}, []])
def test_web_app_explains_bad_requests(url, body):
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(url, body)
    assert caught.value.code == 400
