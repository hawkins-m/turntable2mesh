"""Live SAM 2 preview of anchor frames while clicking (owner, 2026-11-22), and the turntable check
for keep points. No Qt here: the Fix page runs `LivePreview` on its own thread and draws results.

**Live preview:** after every click, removal click or lasso on an anchor frame, SAM 2 (image mode,
the old picker's preview server: one long-lived GPU worker, GPU 0 by default) masks that frame from
the anchor's prompts; the result is combined with the backdrop mask exactly as the mask stage
does (`cleanup.combine`, then the frame's own lassos exactly: `cleanup.exact_lassos`), so the
overlay shows kept (green), removed by SAM 2 or a remove lasso (red) and removed by the backdrop
model (blue). Requests made while one runs are coalesced: only the latest is run.

**Turntable check:** a keep point on pixels the backdrop model removes, or (on a ring with masks)
inside the ring's fitted turntable and outside its object mask, is probably meant as a removal:
the page warns at once, with Undo. A ring without masks gets the backdrop check only (see
`turntable_region`).
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

Request = tuple[str, int, dict]  # (ring, frame, worker request without "out")
Result = tuple[str, int, np.ndarray | None, float, str]  # ring, frame, final mask, s, error


class LivePreview:
    """One background thread around a SAM 2 preview server. `submit(key, frame_inputs)` queues a
    request (replacing any waiting one); `on_result(ring, frame, final, seconds, error)` is called
    on that thread when it ends. `server_factory()` returns a context manager with
    `request(dict) -> dict` (tests pass a fake; default: `gpu.runner.PreviewServer`)."""

    def __init__(self, on_result: Callable[..., None], gpu: int = 0,
                 server_factory: Callable[[], Any] | None = None, weights: str | None = None
                 ) -> None:  # fmt: skip
        self.on_result = on_result
        self.gpu, self.weights = gpu, weights
        self.server_factory = server_factory
        self._pending: dict | None = None
        self._cv = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self.busy = False
        self.tmp = Path(tempfile.mkdtemp(prefix="t2m-live-"))

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="live-preview", daemon=True)
            self._thread.start()

    def submit(self, ring: str, frame: int, image: Path, fg: Path | None, prompt: dict) -> None:
        with self._cv:
            self._pending = {"ring": ring, "frame": frame, "image": str(image),
                             "fg": str(fg) if fg else None, "prompt": prompt}  # fmt: skip
            self.busy = True
            self._cv.notify()
        self.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._pending = None
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=15)
            self._thread = None

    def _server(self):
        if self.server_factory is not None:
            return self.server_factory()
        from turntable2mesh.gpu.runner import PreviewServer

        return PreviewServer(str(self.weights), self.gpu)

    def _loop(self) -> None:
        try:
            with self._server() as server:
                while True:
                    with self._cv:
                        while self._pending is None and not self._stop:
                            self._cv.wait()
                        if self._stop:
                            return
                        req, self._pending = self._pending, None
                    self._run(server, req)
        except Exception as e:  # noqa: BLE001 - the page shows it; editing goes on without
            log.warning("live preview stopped: %s", e)
            self.busy = False
            self.on_result("", -1, None, 0.0, f"live preview unavailable: {e}")

    def _run(self, server, req: dict) -> None:
        from PIL import Image

        from turntable2mesh.qa import cleanup

        t = time.monotonic()
        out = self.tmp / f"{req['ring']}_{req['frame']}.png"
        err, final = "", None
        try:
            res = server.request({"image": req["image"], "fg": req["fg"],
                                  "prompt": req["prompt"], "out": str(out)})  # fmt: skip
            if not res.get("ok"):
                err = str(res.get("error", "SAM 2 failed"))
            else:
                obj = np.asarray(Image.open(out), np.float32) / 255
                fg = (np.asarray(Image.open(req["fg"]).convert("L"), np.float32) / 255
                      if req["fg"] else np.ones_like(obj))  # fmt: skip
                final = cleanup.combine(fg, obj)
                pr = req["prompt"]
                if pr.get("lasso") or pr.get("cut"):  # exact on this frame, as the mask stage
                    final, _ = cleanup.exact_lassos(final, fg, [(pr.get("lasso"), pr.get("cut"))])
                final = final.astype(np.float32)
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        with self._cv:
            self.busy = self._pending is not None
        self.on_result(req["ring"], req["frame"], final, time.monotonic() - t, err)


def frame_inputs(root: Path, stem: str) -> tuple[Path, Path | None, tuple[int, int]]:
    """(ML image, backdrop mask or None, ML size) of one frame: what SAM 2 previews run on."""
    from PIL import Image

    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import backdrop, mask

    proj = Project.open(root)
    ml = proj.root / mask.frame_index(proj)[stem].ml
    fg = backdrop.fg_dir(proj) / f"{stem}.png"
    with Image.open(ml) as im:
        size = im.size
    return ml, (fg if fg.is_file() else None), size


def sam2_weights(root: Path) -> str:
    from turntable2mesh.core.project import Project
    from turntable2mesh.ml import registry
    from turntable2mesh.stages.mask import SAM2

    w = registry.weights_path(Project.open(root).config, SAM2)
    registry.verify(w, registry.MODELS[SAM2])
    return str(w)


# --- the turntable check ----------------------------------------------------------------------


def turntable_region(root: Path, ring: str, width: int = 400) -> np.ndarray | None:
    """The ring's turntable minus its current object mask (frame 0), as a bool mask `width` px
    wide: from the mask stage's fitted turntable. None on a ring without masks: there the
    turntable can't be told from an object standing on it (tried on RadeonHD3870, a patterned
    disc under a card: pixels static across the ring, pixels dark in most frames, and an ellipse
    with the disc's colour all marked the card), so only the backdrop check applies."""
    from PIL import Image

    from turntable2mesh.core.project import Project
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.qa import turntable as T
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    proj = Project.open(root)
    man = load_manifest(proj, mask.NAME, ring)
    s = man.summary if man is not None else {}
    if not (s.get("turntable") and s.get("turntable_ok")):
        return None
    r = next(x for x in load_grouping(proj).rings if x.id == ring)
    fin = mask.ring_dir(proj, ring) / "final" / f"{r.frames[0]}.png"
    ml = proj.root / mask.frame_index(proj)[r.frames[0]].ml
    with Image.open(ml) as im:
        W, H = im.size
    h = round(width * H / W)
    cx, cy, a, b, t, deg = s["turntable"]
    region = (
        T.Turntable(cx, cy, a, b, t, float(np.radians(deg))).scaled(width / W).region((h, width))
    )
    if fin.is_file():
        obj = np.asarray(Image.open(fin).convert("L").resize((width, h))) > 127
        region &= ~obj
    return region


def keep_point_warning(x: float, y: float, size: tuple[int, int], fg: np.ndarray | None,
                       region: np.ndarray | None) -> str | None:  # fmt: skip
    """The warning for a keep point at scene (x, y) of a frame of `size` (the backdrop mask
    `fg`, 0-1, and the turntable region, any resolution), or None."""

    def at(m: np.ndarray):
        mh, mw = m.shape
        return m[
            min(mh - 1, max(0, int(y * mh / size[1]))), min(mw - 1, max(0, int(x * mw / size[0])))
        ]

    if region is not None and at(region):
        return "Point on turntable. Shift-click removes."
    if fg is not None and at(fg) <= 0.5:
        return "Point on backdrop. Shift-click removes."
    return None
