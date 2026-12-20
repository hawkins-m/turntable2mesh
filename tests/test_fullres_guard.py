"""The fullres export's RAM guard: as many render workers as fit in
free RAM under the shared memguard reservation; waits for other guarded stages, refuses alone."""

from __future__ import annotations

import pytest

from turntable2mesh.core import memguard
from turntable2mesh.exporters import fullres

MP = 9566 * 6374 / 1e6  # the Radeon / Asuka camera, 61.0 MP


def test_prediction_covers_the_measured_peaks():
    assert fullres.worker_peak(MP) == pytest.approx(5.3, abs=0.05)  # one worker measured 5.3
    assert 40.8 <= fullres.predicted_peak(420, MP, 8) <= 40.8 * 1.15  # Radeon: 44.3
    assert 38.1 <= fullres.predicted_peak(326, MP, 8) <= 38.1 * 1.20  # Asuka: 43.9
    assert fullres.parent_peak(10) == fullres.PARENT_FLOOR_GIB


def test_workers_fit_free_ram():
    assert fullres.fit_workers(8, 420, MP, 60.0, 0.0) == 8  # 44.3 x 1.1 = 48.7
    assert fullres.fit_workers(8, 420, MP, 30.0, 0.0) == 4  # (30 / 1.1 - 1.9) // 5.3
    assert fullres.fit_workers(8, 420, MP, 30.0, 10.0) == 3  # another stage may still grow
    assert fullres.fit_workers(8, 420, MP, 7.0, 0.0) == 0


def test_guard_takes_a_reservation_others_see(monkeypatch):
    monkeypatch.setattr(fullres, "memguard_free", lambda: 30.0)
    proj = type("P", (), {"root": type("R", (), {"name": "proj"})()})()
    n, res = fullres.guard(proj, 8, 420, MP)
    assert n == 4
    held = [o for o in memguard.live() if o["name"] == "export[fullres]"]
    assert len(held) == 1 and held[0]["predicted_gib"] == pytest.approx(
        fullres.predicted_peak(420, MP, 4), abs=0.01
    )
    res.release()
    assert not [o for o in memguard.live() if o["name"] == "export[fullres]"]


def test_guard_refuses_alone_and_waits_beside_another_stage(monkeypatch):
    proj = type("P", (), {"root": type("R", (), {"name": "proj"})()})()
    monkeypatch.setattr(fullres, "memguard_free", lambda: 5.0)
    with pytest.raises(memguard.ResourceBusy, match="one worker needs"):
        fullres.guard(proj, 8, 420, MP)
    other = memguard.Reservation("splat[rgba]", "proj", pid=1)  # a live process: init
    assert other.try_take(1.0, lambda: 100.0).ok
    frees = iter([5.0, 40.0, 40.0])  # one reading per check, one for the reservation
    monkeypatch.setattr(fullres, "memguard_free", lambda: next(frees))
    slept: list[float] = []
    n, res = fullres.guard(proj, 8, 420, MP, sleep=slept.append)
    assert slept == [memguard.POLL_OTHERS_S] and n >= 1
    res.release()
    other.release()
