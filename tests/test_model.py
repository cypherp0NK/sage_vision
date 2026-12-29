import numpy as np
import pytest
from PIL import Image

from sage_vision import metrics
from sage_vision.data import parse_log, screen_to_image
from sage_vision.features import FEATURES, blur, extract
from sage_vision.model import AttentionNet, Batch, Ensemble, log_softmax, train


def test_blur_keeps_flat_areas_flat_right_up_to_the_edge():
    np.testing.assert_allclose(blur(np.full((20, 30), 3.0), 5.0), 3.0)


@pytest.mark.parametrize("size", [(800, 400), (300, 900), (40, 40)])
def test_features_have_one_row_per_cell(size):
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    x = extract(image)
    assert max(x.shape[:2]) == 64 and x.shape[2] == len(FEATURES)
    assert np.isfinite(x).all()


def test_blank_design_gives_no_content_signal():
    x = extract(Image.new("RGB", (400, 300), "navy"))
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[..., :19], 0)


def test_softmax_is_normalised_within_each_design():
    p = np.exp(log_softmax(np.array([1.0, 2.0, 1000.0, 999.0, -5.0]), np.array([0, 2])))
    assert p[:2].sum() == pytest.approx(1) and p[2:].sum() == pytest.approx(1)


def test_backpropagation_matches_finite_differences():
    rng = np.random.default_rng(1)
    batch = Batch.stack(
        [rng.standard_normal((n, 5)) for n in (7, 11)],
        [rng.integers(0, 4, n).astype(float) + 1 for n in (7, 11)],
    )
    net = AttentionNet.random(5, (6, 4), rng)
    net.weights = [w.astype(float) for w in net.weights]
    _, gradient = net.loss_and_gradient(batch)
    for k, w in enumerate(net.weights):
        direction = rng.standard_normal(w.shape)
        losses = []
        for sign in (1, -1):
            moved = AttentionNet([*net.weights])
            moved.weights[k] = w + sign * 1e-6 * direction
            losses.append(moved.loss_and_gradient(batch)[0])
        numeric = (losses[0] - losses[1]) / 2e-6
        assert np.sum(gradient[k] * direction) == pytest.approx(numeric, rel=1e-4, abs=1e-8)


def test_training_learns_a_simple_rule():
    """People always look at the cell with the largest first feature."""
    rng = np.random.default_rng(2)
    xs = [rng.standard_normal((50, 3)).astype(np.float32) for _ in range(80)]
    counts = [np.eye(50, dtype=np.float32)[x[:, 0].argmax()] for x in xs]
    net, loss = train(xs[:70], counts[:70], xs[70:], counts[70:], epochs=60, learning_rate=0.01)
    assert loss < 0.6 * np.log(50)


def test_metrics_at_chance_and_perfect():
    counts = np.zeros((10, 10))
    counts[2, 3] = 5
    flat, sharp = np.full((10, 10), 0.01), counts / counts.sum()
    assert metrics.auc(flat, counts) == 0.5
    assert metrics.nss(flat, counts) == 0
    assert metrics.auc(sharp, counts) == pytest.approx(0.995)
    assert metrics.nss(sharp, counts) == pytest.approx(np.sqrt(99))
    assert metrics.bits(sharp, flat, counts) == pytest.approx(np.log2(100))


def test_count_map_puts_points_in_the_right_cells():
    counts = metrics.count_map(np.array([[0.0, 0.0], [0.99, 0.5], [0.99, 0.5]]), (4, 8))
    assert counts[0, 0] == 1 and counts[2, 7] == 2 and counts.sum() == 3


def test_gaze_is_mapped_through_the_empty_bars():
    # A square design on a 1920 x 1200 screen fills the middle 1200 pixels.
    assert screen_to_image(0.5, 0.5, 500, 500) == pytest.approx((0.5, 0.5))
    assert screen_to_image(360 / 1920, 0.0, 500, 500) == pytest.approx((0, 0))
    assert screen_to_image(0.1, 0.5, 500, 500)[0] < 0


def test_log_parser_skips_invalid_rows():
    log = (
        "MEDIA_NAME,FPOGX,FPOGY,FPOGS,FPOGD,FPOGV\n"
        "a.jpg,0.5,0.25,1.0,0.2,1\n"
        "a.jpg,0.9,0.9,1.2,0.2,0\n"
        ",0.5,0.5,1.4,0.2,1\n"
    )
    assert parse_log(log) == [("a", 0.5, 0.25, 1.0, 0.2)]


def test_ensemble_survives_saving(tmp_path):
    rng = np.random.default_rng(3)
    nets = [AttentionNet.random(4, (5, 3), rng) for _ in range(2)]
    model = Ensemble(nets, np.array([0, 2, 3, 5]))
    features = rng.standard_normal((6, 9, 7))
    p = model.predict(features)
    assert p.shape == (6, 9) and p.sum() == pytest.approx(1) and (p > 0).all()
    model.save(tmp_path / "m.npz")
    np.testing.assert_allclose(Ensemble.load(tmp_path / "m.npz").predict(features), p)
