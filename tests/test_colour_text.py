import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from sage_vision.colour import (
    COLOUR_BLINDNESS,
    contrast_ratio,
    simulate_colour_blindness,
    to_lab,
    to_linear,
    to_srgb,
)
from sage_vision.text import connected_boxes, find_text


def rgb(code: str) -> np.ndarray:
    return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)]) / 255


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [("#000000", "#ffffff", 21.0), ("#777777", "#ffffff", 4.48), ("#336699", "#336699", 1.0)],
)
def test_contrast_matches_published_values(a, b, expected):
    assert contrast_ratio(rgb(a), rgb(b)) == pytest.approx(expected, abs=0.01)
    assert contrast_ratio(rgb(a), rgb(b)) == contrast_ratio(rgb(b), rgb(a))


def test_lab_matches_known_colours():
    np.testing.assert_allclose(to_lab(np.ones(3)), [100, 0, 0], atol=0.02)
    np.testing.assert_allclose(to_lab(rgb("#ff0000")), [53.24, 80.09, 67.20], atol=0.05)


def test_srgb_curve_round_trip():
    values = np.linspace(0, 1, 101)
    np.testing.assert_allclose(to_srgb(to_linear(values)), values, atol=1e-6)


@pytest.mark.parametrize("kind", COLOUR_BLINDNESS)
def test_greys_look_the_same_to_everyone(kind):
    greys = np.repeat(np.linspace(0, 1, 11)[:, None], 3, axis=1)
    np.testing.assert_allclose(simulate_colour_blindness(greys, kind), greys, atol=1e-3)


def test_red_and_green_become_similar_without_green_cones():
    pair = np.stack([rgb("#b05a2c"), rgb("#6e7a2a")])
    before = np.linalg.norm(np.diff(to_lab(pair), axis=0))
    after = np.linalg.norm(np.diff(to_lab(simulate_colour_blindness(pair, "deuteranopia")), axis=0))
    assert after < 0.4 * before


def test_connected_boxes_joins_diagonals_and_separates_islands():
    mask = np.zeros((6, 8), bool)
    mask[0, 0] = mask[1, 1] = mask[2, 0] = True
    mask[4:6, 5:8] = True
    assert sorted(connected_boxes(mask)) == [(0, 0, 2, 3), (5, 4, 8, 6)]
    assert connected_boxes(np.zeros((3, 3), bool)) == []


def page(ink: str, paper: str, size: int = 22) -> Image.Image:
    image = Image.new("RGB", (640, 200), paper)
    ImageDraw.Draw(image).text(
        (60, 80), "Reserve your seat today", fill=ink, font=ImageFont.load_default(size=size)
    )
    return image


@pytest.mark.parametrize(
    ("ink", "paper", "passes"),
    [("#111111", "#ffffff", True), ("#ffffff", "#1f3b73", True), ("#b5b5b5", "#ffffff", False)],
)
def test_text_is_found_and_judged(ink, paper, passes):
    lines = find_text(page(ink, paper, size=16))
    assert len(lines) == 1
    line = lines[0]
    assert line.box[0] * 640 == pytest.approx(60, abs=6)
    assert line.passes is passes
    assert line.contrast == pytest.approx(contrast_ratio(rgb(ink), rgb(paper)), rel=0.2)


def test_large_text_may_have_less_contrast():
    small, large = (find_text(page("#888888", "#ffffff", size)) for size in (16, 44))
    assert (small[0].needed, large[0].needed) == (4.5, 3.0)
    assert not small[0].passes and large[0].passes


def test_no_text_on_blank_or_noise():
    noise = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    assert find_text(Image.new("RGB", (300, 200), "teal")) == []
    assert find_text(Image.fromarray(noise)) == []
