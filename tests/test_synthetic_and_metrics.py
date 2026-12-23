import numpy as np

from dml_matting_lab.metrics import (
    boundary_mae_255,
    excess_flicker_255,
    foreground_iou,
    mae_255,
    min_frame_foreground_recall,
)
from dml_matting_lab.synthetic import generate_clip


def test_synthetic_is_deterministic_and_bounded():
    a = generate_clip(n_frames=6, width=160, height=120, seed=3)
    b = generate_clip(n_frames=6, width=160, height=120, seed=3)
    assert a.frames.shape == (6, 120, 160, 3)
    assert a.frames.dtype == np.float32
    assert np.allclose(a.frames, b.frames)
    assert np.allclose(a.gt_alpha, b.gt_alpha)
    assert a.frames.min() >= 0.0 and a.frames.max() <= 1.0
    assert a.gt_alpha.min() >= 0.0 and a.gt_alpha.max() <= 1.0


def test_identical_predictions_pass_every_metric():
    clip = generate_clip(n_frames=5, width=96, height=96, seed=1)
    a = clip.gt_alpha
    assert mae_255(a, a) == 0.0
    assert boundary_mae_255(a, a) == 0.0
    assert excess_flicker_255(a, a) == 0.0
    assert foreground_iou(a, a) == 1.0
    assert min_frame_foreground_recall(a, a) == 1.0


def test_single_frame_dropout_is_caught_by_worst_frame_recall():
    rng = np.random.default_rng(0)
    ref = np.zeros((5, 120, 160), dtype=np.float32)
    ref[:, 30:90, 40:120] = 1.0
    pred = ref.copy()
    pred[2, :, 40:60] = 0.0  # lose a 20px strip on one single frame
    assert min_frame_foreground_recall(pred, ref) < 0.80
    assert excess_flicker_255(pred, ref) > 0.0
    # Global MAE is small, which is why it alone is insufficient:
    assert mae_255(pred, ref) < 4.0  # passes a naive MAE<4 gate while losing the strip
