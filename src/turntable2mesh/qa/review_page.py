"""`turntable2mesh review <project> --sheet`: one HTML page of every pending review item, with the
command to copy for each. A stopgap until the Phase 4 Review screen.

Sections: autofix candidates (current | candidate, full frame and zoomed on the changed area),
frames a correction changed outside its window (correction mode), and frames whose clicks
near the turntable weren't placed (thumbnail with those clicks in magenta). Written to
50_reports/review/ (index.html + jpg), outside every stage's outputs.
"""

from __future__ import annotations

import html
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from turntable2mesh.core.project import Project
from turntable2mesh.stages import autofix

CSS = """
:root { --bg:#fafafa; --fg:#1d1d1f; --muted:#666; --card:#fff; --line:#ddd; --code:#f0f0f0; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161616; --fg:#eee; --muted:#999; --card:#222; --line:#333; --code:#2c2c2c; }
}
body { background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif;
       margin:0 auto; max-width:1700px; padding:16px; }
h1 { font-size:20px; } h2 { font-size:17px; margin-top:32px; border-bottom:1px solid var(--line); }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px;
        padding:12px; margin:12px 0; }
.card h3 { margin:0 0 6px; font-size:15px; }
.meta { color:var(--muted); margin-bottom:8px; }
.imgs { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
.imgs img, .thumb img { width:100%; height:auto; display:block; }
.thumb { max-width:640px; }
.cmd { display:flex; gap:6px; align-items:center; margin-top:6px; }
.cmd code { background:var(--code); padding:4px 8px; border-radius:4px; flex:1;
            overflow-x:auto; white-space:nowrap; }
button { cursor:pointer; padding:3px 10px; }
.note { color:var(--muted); font-size:13px; }
.prev { background:#fff3c4; color:#5a4500; padding:1px 6px; border-radius:4px; }
@media (prefers-color-scheme: dark) { .prev { background:#4a3d10; color:#ffe9a8; } }
"""

JS = """
function cp(b){navigator.clipboard.writeText(b.previousElementSibling.textContent)
 .then(()=>{b.textContent='copied';setTimeout(()=>b.textContent='copy',1200)});}
"""


def page_dir(project: Project) -> Path:
    return project.reports_dir / "review"


def _cli_path(project: Project) -> str:
    p = str(project.root)
    home = str(Path.home())
    return "~" + p[len(home) :] if p.startswith(home + "/") else p


def _cmd(text: str) -> str:
    return (
        f'<div class="cmd"><code>{html.escape(text)}</code>'
        '<button onclick="cp(this)">copy</button></div>'
    )


def _save(im: Image.Image, d: Path, name: str) -> str:
    im.convert("RGB").save(d / name, quality=88)
    return name


def _frames_list(frames: list[int]) -> str:
    return ",".join(str(f) for f in sorted(frames))


def _bands(project: Project) -> dict:
    """Per ring, the turntable rim band at ML size (as autofix's guard uses it), or None."""
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import mask

    p = autofix.params_for(project)
    fi = mask.frame_index(project)
    out: dict = {}
    for ring, frames in autofix._ring_frames(project).items():
        m = load_manifest(project, mask.NAME, ring)
        tt = (m.summary if m else {}).get("turntable")
        f0 = fi[frames[0]]
        w, h = Image.open(project.root / f0.ml).size
        out[ring] = autofix.rim_band(tt, (h, w), w / f0.proxy_size[0], p) if tt else None
    return out


def zoom_box(cur: np.ndarray, cand: np.ndarray, band: np.ndarray | None):
    """Zoom on what the candidate adds in the rim band (why it's in review); without a
    band, or no gain in it, on everything that changed."""
    changed = cand ^ cur
    gain = cand & ~cur & band if band is not None else None
    rim = gain is not None and bool(gain.any())
    ys, xs = np.nonzero(gain if rim else changed)
    if not len(xs):
        return None, ""
    b = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    box = autofix._zoom_box([{"bbox": b}], (cur.shape[1], cur.shape[0]))
    return box, "rim gain" if rim else "all changes"


def _prev(r: dict) -> str:
    t = autofix.previously_text(r)
    return f" <span class='prev'>{html.escape(t)} (information, not a decision)</span>" if t else ""


def write(project: Project) -> tuple[Path, int]:
    """Write the page; returns (path, number of pending items)."""
    d = page_dir(project)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    stems = autofix._ring_frames(project)
    pending = [
        r | {"stem": r.get("stem") or stems[r["ring"]][r["frame"]]}
        for r in autofix.review_items(project)
        if r["status"] == "pending"
    ]
    cands = [r for r in pending if r.get("candidate")]
    outside = [r for r in pending if r["kind"] == autofix.OUTSIDE_KIND]
    clicks = [r for r in pending if not r.get("candidate") and r["kind"] != autofix.OUTSIDE_KIND]
    has_cand = {(r["ring"], r["frame"]) for r in cands}
    bands = _bands(project) if cands else {}
    base = f"uv run turntable2mesh review {_cli_path(project)}"
    out = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>Review {project.root.name}"
        f"</title><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<style>{CSS}</style><script>{JS}</script></head><body>",
        f"<h1>Review: {html.escape(project.root.name)}</h1>",
        f"<p class='meta'>{len(pending)} pending: {len(cands)} candidates, "
        f"{len(outside)} changed outside a correction's window, {len(clicks)} with clicks not "
        "placed. Run commands from the repo root. Re-run "
        "<code>turntable2mesh review --sheet</code> after deciding to refresh this page. "
        "Decisions take effect on the next "
        "<code>turntable2mesh run</code>.</p>",
    ]

    # candidates, grouped by ring; one command per group that restores the same corrections
    out.append("<h2>Candidates (current | candidate)</h2>")
    if not cands:
        out.append("<p class='note'>None pending.</p>")
    groups: dict[tuple, list[dict]] = {}
    for r in sorted(cands, key=lambda r: (r["ring"], r["frame"])):
        sig = tuple(sorted((c["frame"], c.get("source", "")) for c in r.get("corrections") or []))
        groups.setdefault((r["ring"], sig), []).append(r)
    for (ring, sig), rs in groups.items():
        frames = [r["frame"] for r in rs]
        if len(rs) > 1:
            restore = ", ".join(f"f{f}" for f, _ in sig)
            out.append(
                f"<div class='card'><h3>{ring} {_frames_list(frames)}: same corrections</h3>"
                f"<div class='meta'>Accepting any one of these restores the corrections on "
                f"{restore}; the others then only need closing. To decide the group at once:"
                f"</div>{_cmd(f'{base} --accept {ring}:{_frames_list(frames)}')}"
                f"{_cmd(f'{base} --reject {ring}:{_frames_list(frames)}')}</div>"
            )
        for r in rs:
            k = r["frame"]
            cur = autofix._final(project, ring, k)
            cand = np.asarray(Image.open(project.root / r["candidate"])) > 127
            box, what = zoom_box(cur, cand, bands.get(ring))
            stem = r.get("stem", "")
            names = [
                _save(autofix._tile(project, ring, k, cur, "current"), d, f"{ring}_{k}_cur.jpg"),
                _save(
                    autofix._tile(project, ring, k, cand, "candidate"), d, f"{ring}_{k}_cand.jpg"
                ),
            ]
            if box is not None:
                names += [
                    _save(
                        autofix._tile(project, ring, k, cur, f"current (zoom: {what})", zoom=box),
                        d,
                        f"{ring}_{k}_cur_zoom.jpg",
                    ),
                    _save(
                        autofix._tile(
                            project, ring, k, cand, f"candidate (zoom: {what})", zoom=box
                        ),
                        d,
                        f"{ring}_{k}_cand_zoom.jpg",
                    ),
                ]
            restores = ", ".join(f"f{c['frame']}" for c in r.get("corrections") or []) or "none"
            also = (
                " Also listed below for clicks not placed; this decision closes both."
                if any((x["ring"], x["frame"]) == (ring, k) for x in clicks)
                else ""
            )
            imgs = "".join(f"<img src='{n}' loading='lazy' alt=''>" for n in names)
            out.append(
                f"<div class='card' id='{ring}-{k}'><h3>{ring}:{k} &nbsp; {html.escape(stem)}"
                f"{_prev(r)}</h3>"
                f"<div class='meta'>+{r.get('rim_gain_px')} px in the turntable rim (ML size); "
                f"round {r.get('round')}; accept restores the corrections on {restores}.{also}"
                f"</div><div class='imgs'>{imgs}</div>"
                f"{_cmd(f'{base} --accept {ring}:{k}')}{_cmd(f'{base} --reject {ring}:{k}')}</div>"
            )

    if outside:
        out.append("<h2>Changed outside a correction's window (correction mode)</h2>")
        for r in sorted(outside, key=lambda r: (r["ring"], r["frame"])):
            ring, k = r["ring"], r["frame"]
            cur = autofix._final(project, ring, k)
            n = _save(autofix._tile(project, ring, k, cur, "current"), d, f"{ring}_{k}_out.jpg")
            out.append(
                f"<div class='card'><h3>{ring}:{k} &nbsp; {html.escape(r.get('stem', ''))}"
                f"{_prev(r)}</h3>"
                f"<div class='meta'>changed {r.get('changed_px')} px by the correction on frame "
                f"{r.get('edit_frame')} ({html.escape(r.get('cause', ''))}). Accept keeps it; to "
                "undo it, edit that correction in the picker.</div>"
                f"<div class='thumb'><img src='{n}' loading='lazy' alt=''></div>"
                f"{_cmd(f'{base} --accept {ring}:{k}')}</div>"
            )

    out.append("<h2>Clicks near the turntable not placed</h2>")
    if not clicks:
        out.append("<p class='note'>None pending.</p>")
    for r in sorted(clicks, key=lambda r: (r["ring"], r["frame"])):
        ring, k = r["ring"], r["frame"]
        cur = autofix._final(project, ring, k)
        pts = r.get("clicks_not_placed", [])
        n = _save(
            autofix._tile(
                project, ring, k, cur, f"{len(pts)} click(s) not placed (magenta)", clicks=((), pts)
            ),
            d,
            f"{ring}_{k}_clicks.jpg",
        )
        if (ring, k) in has_cand:
            how = f"Decided with its candidate (<a href='#{ring}-{k}'>above</a>)."
            cmds = ""
        else:
            how = (
                "No candidate: reject keeps the current mask; or correct the frame in the picker "
                "(<code>turntable2mesh prompt --correct</code>)."
            )
            cmds = _cmd(f"{base} --reject {ring}:{k}")
        out.append(
            f"<div class='card'><h3>{ring}:{k} &nbsp; {html.escape(r.get('stem', ''))}"
            f"{_prev(r)}</h3>"
            f"<div class='meta'>{how}</div>"
            f"<div class='thumb'><img src='{n}' loading='lazy' alt=''></div>{cmds}</div>"
        )
    out.append("</body></html>")
    page = d / "index.html"
    page.write_text("\n".join(out))
    return page, len(pending)
