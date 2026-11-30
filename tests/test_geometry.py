import numpy as np
import pytest

from app.pipeline import geometry as geo


def _maps(ax=4.0, bx=0.0, ay=0.0, by=1.5, cell=(13, 10), size=26):
    aff = np.zeros((6, size, size), np.float32)
    aff[0], aff[1], aff[3], aff[4] = ax, bx, ay, by
    prob = np.zeros((size, size), np.float32)
    prob[cell] = 0.9
    return prob, aff


def test_letterbox_keeps_aspect_and_pads_bottom_right():
    img = np.full((100, 200, 3), 255, np.uint8)
    canvas, scale = geo.letterbox_top_left(img, 208)
    assert canvas.shape == (208, 208, 3) and scale == pytest.approx(1.04)
    assert canvas[:104].min() == 255 and canvas[104:].max() == 0


def test_model_input_shape_and_normalisation():
    x = geo.to_model_input(np.zeros((208, 208, 3), np.uint8))
    assert x.shape == (1, 3, 208, 208) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == pytest.approx(-0.485 / 0.229, rel=1e-5)


def test_decode_axis_aligned_plate():
    prob, aff = _maps()
    corners, scores, cells = geo.decode_topk(prob, aff, stride=8, topk=1)
    cx, cy = (10 + 0.5) * 8, (13 + 0.5) * 8
    np.testing.assert_allclose(corners[0], [[cx - 16, cy - 6], [cx + 16, cy - 6], [cx + 16, cy + 6], [cx - 16, cy + 6]])
    assert scores[0] == pytest.approx(0.9) and tuple(cells[0]) == (13, 10)


def test_clamp_modes_differ_only_in_which_term_is_clamped():
    prob, aff = _maps(ay=-1.0)  # right side of the plate higher than the left
    tilt = lambda mode: float(np.ptp(geo.decode_topk(prob, aff, 8, 1, mode)[0][0][:2, 1]))  # noqa: E731
    assert tilt("loss") == pytest.approx(8.0) and tilt("none") == pytest.approx(8.0)
    assert tilt("thesis") == pytest.approx(0.0)  # thesis decoder removes this tilt
    prob, aff = _maps(by=-1.5)  # negative height: clamped by "loss", kept by "thesis"
    height = lambda mode: geo.quad_side_lengths(geo.decode_topk(prob, aff, 8, 1, mode)[0][0])[1]  # noqa: E731
    assert height("loss") == pytest.approx(0.0) and height("thesis") == pytest.approx(12.0)


def test_decode_rejects_unknown_clamp():
    with pytest.raises(ValueError):
        geo.decode_topk(*_maps(), stride=8, clamp="bogus")


def test_quad_checks():
    sq = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], np.float32)
    assert geo.is_convex(sq) and geo.quad_area(sq) == pytest.approx(50)
    bowtie = sq[[0, 1, 3, 2]]
    assert not geo.is_convex(bowtie)
    assert geo.quad_side_lengths(sq) == (10.0, 5.0)


def test_polygon_iou_and_nms():
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    assert geo.polygon_iou(a, a) == pytest.approx(1.0)
    assert geo.polygon_iou(a, a + [5, 0]) == pytest.approx(1 / 3, abs=1e-3)
    assert geo.polygon_iou(a, a + 100) == 0.0
    corners = np.stack([a, a + 1, a + 100])
    assert geo.nms_quads(corners, np.array([0.9, 0.8, 0.7]), 0.3) == [0, 2]


def test_rectify_recovers_a_warped_plate():
    plate = np.zeros((40, 160, 3), np.uint8)
    plate[:, :80] = 255
    quad = np.array([[50, 60], [205, 40], [210, 80], [55, 100]], np.float32)
    import cv2

    src = np.array([[0, 0], [159, 0], [159, 39], [0, 39]], np.float32)
    scene = cv2.warpPerspective(plate, cv2.getPerspectiveTransform(src, quad), (300, 200))
    out = geo.rectify(scene, quad, (160, 40))
    assert out.shape == (40, 160, 3)
    assert out[5:35, 5:70].mean() > 240 and out[5:35, 90:155].mean() < 15


def test_rectify_output_size_modes():
    quad = np.array([[0, 0], [470, 0], [470, 100], [0, 100]], np.float32)
    assert geo.rectify_output_size(quad, "fixed", (220, 70), 96, 1, 6.5) == (220, 70)
    assert geo.rectify_output_size(quad, "aspect", (220, 70), 96, 1, 6.5) == (451, 96)
    assert geo.rectify_output_size(quad * [10, 1], "aspect", (220, 70), 96, 1, 6.5) == (624, 96)  # clamped


def test_sharpness_orders_sharp_above_blurred():
    import cv2

    rng = np.random.default_rng(0)
    sharp = (rng.random((60, 200)) > 0.5).astype(np.uint8) * 255
    assert geo.sharpness(sharp) > geo.sharpness(cv2.GaussianBlur(sharp, (9, 9), 3))


def test_canonical_corner_order():
    tl_tr_br_bl = np.array([[10, 10], [110, 20], [108, 45], [8, 35]], np.float32)
    q, shift = geo.canonical_corner_order(tl_tr_br_bl)
    assert shift == 0 and np.array_equal(q, tl_tr_br_bl)
    for k in (1, 2, 3):  # cyclic rotations
        q, shift = geo.canonical_corner_order(np.roll(tl_tr_br_bl, -k, axis=0))
        assert shift == (4 - k) % 4 and np.array_equal(q, tl_tr_br_bl)  # index of TL in the input
    q, shift = geo.canonical_corner_order(tl_tr_br_bl[::-1])  # mirrored winding
    assert shift == -1 and np.array_equal(q, tl_tr_br_bl) and geo.quad_area(q) > 0
