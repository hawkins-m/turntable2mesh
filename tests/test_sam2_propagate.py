"""ml.sam2.propagate with a fake SAM 2 video predictor (CP7c, mask VERSION 5).

The fake: every positive click adds a 6x6 block around it to every frame; a mask prompt is
OR'ed into every frame; frame-local state is reset by add_new_mask (as SAM 2 clears that
frame's clicks)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from turntable2mesh.ml import sam2  # noqa: E402

H, W, N = 40, 64, 8


class FakeVideo:
    def __init__(self):
        self.calls: list[tuple] = []
        self.masks_in: dict[int, np.ndarray] = {}
        self.add_all_frames_to_correct_as_cond = False

    def init_state(self, video_path):
        self.calls.append(("init",))
        return {"points": {}, "masks": {}}

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, points, labels,
                              clear_old_points=True):  # fmt: skip
        self.calls.append(("points", frame_idx))
        inference_state["points"].setdefault(frame_idx, []).extend(
            (float(x), float(y), int(lab)) for (x, y), lab in zip(points, labels, strict=True)
        )

    def add_new_mask(self, inference_state, frame_idx, obj_id, mask):
        self.calls.append(("mask", frame_idx))
        m = mask.numpy().astype(bool)
        self.masks_in[frame_idx] = m.copy()
        inference_state["masks"][frame_idx] = m
        inference_state["points"].pop(frame_idx, None)

    def propagate_in_video(self, inference_state, start_frame_idx=0):
        self.calls.append(("propagate",))
        m = np.zeros((H, W), bool)
        for pts in inference_state["points"].values():
            for x, y, lab in pts:
                if lab == 1:
                    m[max(0, int(y) - 3) : int(y) + 3, max(0, int(x) - 3) : int(x) + 3] = True
        for mm in inference_state["masks"].values():
            m |= mm
        logits = torch.from_numpy(np.where(m, 10.0, -10.0)[None, None].astype(np.float32))
        for f in range(N):
            yield f, [1], logits

    def reset_state(self, st):
        self.calls.append(("reset",))


def _run(corrections):
    v = FakeVideo()
    rgbs = [np.zeros((H, W, 3), np.uint8)] * N
    fgs = [np.ones((H, W), np.float32)] * N
    anchors = [{"frame": 0, "pos": [[10, 10]], "neg": [], "lasso": [], "cut": []}]
    out = sam2.propagate(v, None, "unused", rgbs, fgs, anchors, corrections)
    return v, out


CLICK3 = {"frame": 3, "pos": [[40, 30]], "neg": [], "lasso": [], "cut": []}
LASSO5 = {"frame": 5, "pos": [], "neg": [], "lasso": [[[50, 2], [62, 2], [62, 12], [50, 12]]],
          "cut": []}  # fmt: skip


def test_lasso_builds_on_the_frames_current_mask():
    """Figure B_mid f16 (2026-11-10): the lasso's mask prompt came from the anchors-only
    propagation and dropped what a neighbouring correction had restored (the lower block)."""
    v, out = _run([CLICK3, LASSO5])
    m5 = v.masks_in[5]
    assert m5[30, 40]  # the region the click correction on f3 restored is in the prompt
    assert m5[5, 55] and m5[10, 10]  # the lasso and the anchor's region
    assert out[5][30, 40] > 0.5 and out[5][5, 55] > 0.5


def test_without_lassos_the_calls_are_unchanged():
    """Rings with click corrections only: the same predictor calls as mask VERSION 4."""
    v, _ = _run([CLICK3, {**CLICK3, "frame": 6, "pos": [[20, 20]]}])
    assert v.calls == [
        ("init",), ("points", 0), ("propagate",),
        ("points", 3), ("points", 6), ("propagate",), ("reset",),
    ]  # fmt: skip
