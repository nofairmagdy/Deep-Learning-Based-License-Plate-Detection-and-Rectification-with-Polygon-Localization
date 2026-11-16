"""The NumPy serving decoder must reproduce the thesis PyTorch decoders exactly."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from app.pipeline import geometry as geo  # noqa: E402
from research import decoding as research_argmax  # noqa: E402
from research import decoding_top_k as research_topk  # noqa: E402


@pytest.fixture
def maps():
    rng = np.random.default_rng(42)
    logits = rng.standard_normal((1, 2, 26, 26)).astype(np.float32) * 3
    aff = rng.standard_normal((1, 6, 26, 26)).astype(np.float32) * 2  # includes negative terms
    return geo.softmax(logits), aff


def test_thesis_clamp_matches_decoding_top_k(maps):
    prob, aff = maps
    ref_c, ref_s, ref_cells = research_topk.decode_affine_to_corners(
        torch.from_numpy(aff), torch.from_numpy(prob), stride=8, plate_ch=0, clamp_scale=True, topk=10
    )
    c, s, cells = geo.decode_topk(prob[0, 0], aff[0], 8, 10, "thesis")
    np.testing.assert_allclose(c, ref_c[0].numpy(), atol=1e-4)
    np.testing.assert_allclose(s, ref_s[0].numpy(), atol=1e-6)
    np.testing.assert_array_equal(cells, ref_cells[0].numpy())


def test_loss_clamp_matches_original_decoding(maps):
    prob, aff = maps
    ref = research_argmax.decode_affine_to_corners(torch.from_numpy(aff), torch.from_numpy(prob), 8, plate_ch=0)
    c, _, _ = geo.decode_topk(prob[0, 0], aff[0], 8, 1, "loss")
    np.testing.assert_allclose(c[0], ref[0].numpy(), atol=1e-4)


def test_no_clamp_matches_top_k_without_clamping(maps):
    prob, aff = maps
    ref_c, _, _ = research_topk.decode_affine_to_corners(
        torch.from_numpy(aff), torch.from_numpy(prob), stride=8, clamp_scale=False, topk=5
    )
    c, _, _ = geo.decode_topk(prob[0, 0], aff[0], 8, 5, "none")
    np.testing.assert_allclose(c, ref_c[0].numpy(), atol=1e-4)


def test_letterbox_matches_research_inference():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (333, 517, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    scale = 208 / max(h, w)  # research/infer_top_k.py: letterbox_top_left
    nh, nw = int(round(h * scale)), int(round(w * scale))
    ref = cv2.copyMakeBorder(
        cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR),
        0,
        208 - nh,
        0,
        208 - nw,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    canvas, s = geo.letterbox_top_left(img, 208)
    assert s == scale and np.array_equal(canvas, ref)
