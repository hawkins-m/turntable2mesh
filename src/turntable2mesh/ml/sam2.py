"""SAM 2.1 (hiera large) for the object mask (DESIGN.md §4.4 step 2). Import only in a GPU worker.

Pinned checkpoint from the model cache (registry), config from the installed `sam2` package.
Prompts arrive in pixels of the ML proxy (the caller converts the fractions in the prompts
file). Behaviour:
  - a lasso is a mask prompt: the frame's click mask (combined with the backdrop mask) OR
    backdrop pixels inside the polygons; a cut (remove-lasso) takes its polygons out of that
    mask, after the lassos, so a cut wins where both cover a pixel;
  - all anchors (frame 0 and the half-turn frame by default) go in before the first
    propagation, as conditioning frames;
  - corrections on tracked frames need `add_all_frames_to_correct_as_cond=True` and
    `clear_old_points=False`, otherwise SAM 2 silently drops them on the next propagation;
  - bfloat16 autocast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def load_video(weights: Path):
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(CONFIG, ckpt_path=str(weights), device="cuda")


def load_image(weights: Path):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return SAM2ImagePredictor(build_sam2(CONFIG, ckpt_path=str(weights), device="cuda"))


def lasso_mask(shape: tuple[int, int], polygons: list) -> np.ndarray:
    from PIL import Image, ImageDraw

    m = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(m)
    for poly in polygons:
        if len(poly) >= 3:
            d.polygon([tuple(p) for p in poly], fill=255)
    return np.asarray(m) > 127


def _pts(pr: dict):
    pts = np.array(pr["pos"] + pr["neg"], np.float32).reshape(-1, 2)
    lab = np.array([1] * len(pr["pos"]) + [0] * len(pr["neg"]), np.int32)
    return pts, lab


def is_mask_prompt(pr: dict) -> bool:
    return bool(pr.get("lasso") or pr.get("cut"))


def apply_cut(mask: np.ndarray, pr: dict) -> np.ndarray:
    """Remove the cut (remove-lasso) polygons from a boolean mask."""
    if not pr.get("cut"):
        return mask
    return mask & ~lasso_mask(mask.shape, pr["cut"])


def image_mask(predictor, rgb: np.ndarray, pr: dict, fg: np.ndarray | None) -> np.ndarray:
    """Object probability (H, W) for one frame from clicks, OR'd with backdrop pixels inside
    any lasso polygon, minus any cut polygon. pr = {"pos": [[x, y]], "neg": [...],
    "lasso": [[[x, y], ...]], "cut": [...]} (px)."""
    import torch

    from turntable2mesh.qa.cleanup import combine

    h, w = rgb.shape[:2]
    out = np.zeros((h, w), np.float32)
    if pr["pos"] or pr["neg"]:
        pts, lab = _pts(pr)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(rgb)
            m, _, _ = predictor.predict(point_coords=pts, point_labels=lab, multimask_output=False)
        out = m[0].astype(np.float32)
    if pr.get("lasso") and fg is not None:
        base = combine(fg, out) if out.any() else np.zeros((h, w), bool)
        out = (base | (lasso_mask((h, w), pr["lasso"]) & (fg > 0.5))).astype(np.float32)
    return apply_cut(out > 0.5, pr).astype(np.float32) if pr.get("cut") else out


def ring_distance(a: int, b: int, n: int) -> int:
    d = abs(a - b) % n
    return min(d, n - d)


def in_window(frame: int, corrected: list[int], n: int, window: int | None) -> bool:
    """Is `frame` within `window` frames (around the ring) of a corrected frame?"""
    if window is None:
        return True
    return any(ring_distance(frame, k, n) <= window for k in corrected)


def propagate(
    video, image_pred, frames_dir: Path, rgbs, fgs, anchors, corrections, window=None, changes=None
):
    """Object probability per frame for a ring. anchors / corrections: [{frame, pos, neg,
    lasso, cut}] in px. Returns a list of (H, W) float32 arrays.

    Propagation window (DESIGN.md §4.4 step 6): with `window` set, corrections change only frames
    within `window` frames of a corrected frame (wrapping around the ring); the others keep
    the anchors-only result. For those, `changes[frame]` (if a dict is given) receives how
    many pixels inside the backdrop mask the corrections *would* have changed.

    Frame-only corrections (`only`: the Fix page's "This frame") change their own frame only:
    after the passes above, one more pass adds them on top and only their frames take its
    result; every other frame keeps exactly what it gets without them. They open no window."""
    import torch

    n = len(rgbs)
    out: list = [None] * n
    only = [c for c in corrections if c.get("only")]
    corrections = [c for c in corrections if not c.get("only")]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = video.init_state(video_path=str(frames_dir))
        for a in anchors:
            k = a["frame"]
            if is_mask_prompt(a):
                m = image_mask(image_pred, rgbs[k], a, fgs[k]) > 0.5
                video.add_new_mask(
                    inference_state=st, frame_idx=k, obj_id=1, mask=torch.from_numpy(m)
                )
            else:
                pts, lab = _pts(a)
                video.add_new_points_or_box(
                    inference_state=st, frame_idx=k, obj_id=1, points=pts, labels=lab
                )
        for fidx, _ids, logits in video.propagate_in_video(st):
            out[fidx] = (logits[0] > 0).float().cpu().numpy().squeeze()
        if corrections:
            base = list(out)

            def add_clicks(c):
                pts, lab = _pts(c)
                video.add_new_points_or_box(
                    inference_state=st,
                    frame_idx=c["frame"],
                    obj_id=1,
                    points=pts,
                    labels=lab,
                    clear_old_points=False,  # keep the anchor prompts on that frame
                )

            def run_propagation():
                for fidx, _ids, logits in video.propagate_in_video(st, start_frame_idx=0):
                    out[fidx] = (logits[0] > 0).float().cpu().numpy().squeeze()

            masks = [c for c in corrections if is_mask_prompt(c)]
            video.add_all_frames_to_correct_as_cond = True
            try:
                # pass 1: anchors + every click correction. Without lassos or cuts this is the
                # result (the same calls as mask VERSION 4).
                for c in corrections:
                    if c["pos"] or c["neg"]:
                        add_clicks(c)
                run_propagation()
                if masks:
                    # pass 2: a lasso / cut is applied to the frame's *current* mask
                    # (pass 1: what the other corrections made of it), not to the anchors-only
                    # propagation, which may lack parts that neighbouring corrections restored
                    # (figure B_mid f16, 2026-11-10: the lower block). add_new_mask clears the
                    # frame's clicks, so they are added again after it.
                    cur = list(out)
                    for c in masks:
                        k = c["frame"]
                        m = cur[k] > 0.5
                        if c.get("lasso"):
                            m = m | (lasso_mask(m.shape, c["lasso"]) & (fgs[k] > 0.5))
                        m = apply_cut(m, c)
                        video.add_new_mask(
                            inference_state=st, frame_idx=k, obj_id=1, mask=torch.from_numpy(m)
                        )
                        if c["pos"] or c["neg"]:
                            add_clicks(c)
                    run_propagation()
            finally:
                video.add_all_frames_to_correct_as_cond = False
            corrected = [c["frame"] for c in corrections]
            for f in range(n):
                if not in_window(f, corrected, n, window):
                    if changes is not None:
                        diff = ((out[f] > 0.5) ^ (base[f] > 0.5)) & (fgs[f] > 0.5)
                        changes[f] = int(diff.sum())
                    out[f] = base[f]
        if only:
            out = _only_frames(video, st, out, fgs, only)
        video.reset_state(st)
    return out


def _only_frames(video, st, out: list, fgs, only: list) -> list:
    """The frame-only pass: `only` corrections added to the state on top of everything else,
    one propagation, and only their own frames take the new result (`out` is not changed)."""
    import torch

    res = list(out)
    new = list(out)
    video.add_all_frames_to_correct_as_cond = True
    try:
        for c in only:
            if is_mask_prompt(c):
                k = c["frame"]
                m = res[k] > 0.5  # the frame's mask without the fix
                if c.get("lasso"):
                    m = m | (lasso_mask(m.shape, c["lasso"]) & (fgs[k] > 0.5))
                m = apply_cut(m, c)
                video.add_new_mask(
                    inference_state=st, frame_idx=k, obj_id=1, mask=torch.from_numpy(m)
                )
            if c["pos"] or c["neg"]:
                pts, lab = _pts(c)
                video.add_new_points_or_box(
                    inference_state=st,
                    frame_idx=c["frame"],
                    obj_id=1,
                    points=pts,
                    labels=lab,
                    clear_old_points=False,
                )
        for fidx, _ids, logits in video.propagate_in_video(st, start_frame_idx=0):
            new[fidx] = (logits[0] > 0).float().cpu().numpy().squeeze()
    finally:
        video.add_all_frames_to_correct_as_cond = False
    for k in {c["frame"] for c in only}:
        res[k] = new[k]
    return res
