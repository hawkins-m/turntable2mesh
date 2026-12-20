"""The synthetic fixture itself: masks, poses and backdrop behave like a turntable ring."""

from __future__ import annotations

import numpy as np
from fixtures.synth import render_ring


def test_ring_ground_truth():
    ring = render_ring(n_frames=8, height=1.2, size=(160, 120))
    assert len(ring.frames) == 8
    for f in ring.frames:
        assert f.rgb.shape == (120, 160, 3)
        assert f.obj.any() and (f.fg & ~f.obj).any()  # object plus visible turntable
        assert not (f.obj & ~f.fg).any()
        assert np.allclose(f.R @ f.R.T, np.eye(3), atol=1e-9)
    # the camera orbits the object at constant distance (fixed camera, turning object)
    centres = np.array([-f.R.T @ f.t for f in ring.frames])
    r = np.linalg.norm(centres[:, [0, 2]], axis=1)
    assert np.ptp(r) < 1e-9 and np.ptp(centres[:, 1]) < 1e-9


def test_drop_and_backdrop_by_height():
    a = render_ring(4, 1.2, (160, 120), drop={2: 0.3})
    b = render_ring(4, 2.2, (160, 120))
    assert a.frames[2].obj.sum() < a.frames[0].obj.sum() * 0.85
    bg = ~a.frames[0].fg & ~b.frames[0].fg
    diff = np.abs(a.frames[0].rgb[bg].astype(int) - b.frames[0].rgb[bg].astype(int)).mean()
    assert diff > 2  # a different camera height shows a different backdrop
