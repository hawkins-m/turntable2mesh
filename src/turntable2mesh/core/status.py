"""`turntable2mesh status --json`: the project's state as one JSON object for the app and scripts.
Read-only: built from project.toml, frames.json, grouping.toml,
manifests/, the running records and 60_exports/ ("outputs", core/outputs.py); nothing is run or
written.

A unit's state, in this order:

1. "checked" units: the cache key is recomputed (ingest, group, mask, solve, validate, export,
   splat and the mesh stages, about 0.35 s on a typical project); a key that no longer matches
   is "stale",
   except code-only changes that aren't a declared fix: those read "older code" (built with older
   code; core/effects.py), and Process leaves them as they are unless chosen.
   Other units (backdrop, aids, geometry, audit, ...) are checked more cheaply: the upstream output
   digests their manifest recorded must still be the upstream units' current ones.
2. Staleness flows downstream: a unit whose upstream unit is stale, not done or running is
   "stale" even when its own manifest exists, with a reason naming that upstream unit (and the
   unit where the staleness starts). "older code" doesn't flow: the unit's outputs, which are
   what downstream keys hold, are unchanged.
   Exception: a group whose key changed only with the grouping code or rules while grouping.toml
   is confirmed reads "done" with note "confirmed, rules changed" (group_rules_only). A group
   whose inputs changed (an ingest re-run) reads "done" too while grouping.toml is confirmed and
   its rings still fit the photos (`confirmed_rings_current`): a re-run never replaces a confirmed
   grouping.toml, so nothing would change. The aids stage likewise, unless a marker layout is
   configured (its markers feed the geometry fits); with no layout its results only feed the
   grouping proposal.
3. A running record wins over the manifest ("running", "waiting for RAM", "died", "failed",
   "cancelled").
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    Manifest,
    accepted_digests,
    changed_inputs,
    data_digest,
    digest_set,
    freshness,
)

log = logging.getLogger(__name__)
FORMAT = 1

Key = tuple[str, str | None]

# manifest input name -> the upstream unit whose output digest it holds
_SIMPLE: dict[str, Key] = {
    "ingest": ("ingest", None),
    "backdrop": ("backdrop", None),
    "aids": ("aids", None),
    "solve": ("solve", None),
    "validate": ("validate", None),
    "colmap_export": ("export", "colmap"),
    "fullres": ("export", "fullres"),
}
# mesh stages: input name -> stage of the same mask mode
_MESH_LOCAL = {"import": "mesh_import", "densify": "mesh_densify",
               "reconstruct": "mesh_reconstruct"}  # fmt: skip
BUSY = ("running", "waiting for RAM")


def label(k: Key) -> str:
    return k[0] if k[1] is None else f"{k[0]}[{k[1]}]"


@dataclass
class UnitState:
    state: str  # done / stale / older code (from manifests and keys; running records on top)
    checked: bool = False  # own cache key recomputed
    reason: str = ""
    root: Key | None = None  # where the staleness starts
    note: str = ""  # e.g. "confirmed, rules changed" for a group kept done on purpose
    upstream: list[tuple[str, Key]] = field(default_factory=list)  # (input name, unit)
    kind: str = ""  # stale because of: "inputs", "code" or "upstream" (see KINDS)
    root_kind: str = ""  # for "upstream": the kind where it starts ("" when that is not done)
    effect: str = ""  # for code: "none" (no output change expected), "may" or "fix"
    root_effect: str = ""  # the effect where it starts, when that is code

    def stale(self, reason: str, root: Key, kind: str, root_kind: str = "",
              effect: str = "", root_effect: str = "") -> None:  # fmt: skip
        self.state, self.reason, self.root = "stale", reason, root
        self.kind, self.root_kind = kind, root_kind or (kind if kind != "upstream" else "")
        self.effect, self.root_effect = effect, root_effect or effect

    def older(self, reason: str, effect: str) -> None:
        """Built with older code: shown, not spread downstream, not run unless chosen."""
        self.state, self.reason, self.root = OLDER, reason, None
        self.kind, self.effect = "code", effect


OLDER = "older code"
# why a unit is stale; "code" reads "older code" unless it is a declared fix (nothing becomes
# done automatically, except the confirmed-group rule)
KINDS = {
    "inputs": "an input digest, a setting's value or the unit's output files changed",
    "code": "only the stage version, a tool version or the key's make-up changed (settings "
    "added at their defaults count as code)",
    "upstream": "an upstream unit is stale, not done or running",
}


from turntable2mesh.core.effects import classify, older_code  # noqa: E402 (moved there)


def group_rules_only(proj: Project, m: Manifest) -> bool:
    """True when the group key changed only because the grouping code or its rules did (stage
    version, params), while grouping.toml is confirmed and the group's inputs and outputs are
    unchanged. A confirmed grouping.toml is never replaced by a re-run (install_proposal keeps
    it), and mask, solve and export read their rings from it, so nothing downstream is stale."""
    from turntable2mesh.core.stage import outputs_unchanged
    from turntable2mesh.stages import group

    try:
        if not group.load_grouping(proj).confirmed:
            return False
        spec = group.cache_spec(proj, group.params_for(proj))
    except Exception:  # noqa: BLE001
        return False
    return not changed_inputs(m, spec) and outputs_unchanged(proj, m, False)


def confirmed_rings_current(proj: Project) -> bool:
    """grouping.toml is confirmed and its rings still fit the photos: every ring frame is a
    current photo (load_grouping checks it) and no photo is left out of the rings, aids and
    exclusions."""
    from turntable2mesh.stages import group

    try:
        g = group.load_grouping(proj)
    except Exception:  # noqa: BLE001
        return False
    return g.confirmed and not g.unassigned


def _marker_layout(proj: Project) -> bool:
    from turntable2mesh.aids import markers as M

    try:
        return M.project_layout(proj) is not None
    except Exception:  # noqa: BLE001 - an invalid layout: markers ignored
        return False


def _solved_rings(proj: Project) -> list[str] | None:
    try:
        from turntable2mesh.stages.group import load_grouping

        return [r.id for r in load_grouping(proj).rings if r.solve]
    except Exception:  # noqa: BLE001 - no or invalid grouping
        return None


def _upstreams(m: Manifest, have: set[Key], solved: list[str] | None) -> list[tuple[str, Key]]:
    """The upstream units a manifest's recorded inputs come from (inputs that are not units,
    such as "ring" or "prompts", are left to the key check)."""
    out: list[tuple[str, Key]] = []
    for name in m.inputs:
        if name in _SIMPLE:
            out.append((name, _SIMPLE[name]))
        elif m.stage.startswith("mesh_") and name in _MESH_LOCAL:
            out.append((name, (_MESH_LOCAL[name], m.unit)))
        elif name == "mesh" and m.stage == "mesh_texture":
            st = "mesh_refine" if m.params.get("refine") else "mesh_reconstruct"
            out.append((name, (st, m.unit)))
        elif name == "mesh" and m.stage == "mesh_scale":
            out.append((name, ("mesh_texture", m.unit)))
        elif name.startswith("geometry."):
            out.append((name, ("geometry", name.split(".", 1)[1])))
        elif name == "masks":
            rings = solved if solved is not None else sorted(u for s, u in have if s == "mask")
            out += [("masks", ("mask", r)) for r in rings]
    return out


def _key_checks(proj: Project, manifests: dict[Key, Manifest]) -> dict[Key, Any]:
    """freshness() of every unit whose cache key can be recomputed here, a stale one as
    ("stale", kind, words); a unit missing from the result was not checked (its spec needs
    something absent, e.g. OpenMVS or prompts)."""
    out: dict[Key, str | tuple[str, str, str]] = {}

    def attempt(k: Key, fn: Callable[[], CacheSpec]) -> None:
        try:
            spec = fn()
            f = freshness(proj, spec)
            out[k] = ("stale", *classify(proj, manifests[k], spec)) if f == "stale" else f
        except Exception as e:  # noqa: BLE001 - a status shows what it can
            log.debug("%s: key not checked: %s", label(k), e)

    from turntable2mesh.stages import group, ingest, mask, solve, splat

    attempt(("ingest", None), lambda: ingest.cache_spec(proj, ingest.params_for(proj)))
    attempt(("group", None), lambda: group.cache_spec(proj, group.params_for(proj)))

    colmap_version: list[str] = []

    def cv() -> str:
        if not colmap_version:
            from turntable2mesh.colmap import tool

            colmap_version.append(tool.version(tool.colmap_binary(proj.config)))
        return colmap_version[0]

    attempt(("solve", None), lambda: solve.cache_spec(proj, solve.params_for(proj), cv()))
    if ("validate", None) in manifests:
        from turntable2mesh.stages import validate

        attempt(("validate", None), lambda: validate.cache_spec(proj, validate.params_for(proj)))

    try:
        rings = {r.id: r for r in group.load_grouping(proj).rings}
    except Exception:  # noqa: BLE001
        rings = {}
    if any(s == "mask" for s, _ in manifests):
        from turntable2mesh.core import frame_cuts as FC
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.stage import StageResult

        mp = mask.params_for(proj)
        for s, u in manifests:
            if s != "mask" or u not in rings:
                continue

            def mspec(r=rings[u]) -> CacheSpec:
                gm = manifests.get(("geometry", r.id))
                geo = None
                if gm is not None:  # what geometry.run would return from its cache
                    geo = StageResult(stage=gm.stage, unit=gm.unit, status="cached",
                                      key=gm.key, output_digest=gm.output_digest,
                                      summary=gm.summary)  # fmt: skip
                return mask.cache_spec(proj, r, mp, P.load(proj, r.id), geo, FC.load(proj, r.id))

            attempt(("mask", u), mspec)

    from turntable2mesh.exporters import colmap as cx
    from turntable2mesh.exporters import fullres

    if ("export", "colmap") in manifests:
        attempt(("export", "colmap"), lambda: cx.cache_spec(proj, cv()))
    if ("export", "fullres") in manifests:
        attempt(("export", "fullres"), lambda: fullres.cache_spec(proj, fullres.params_for(proj)))
    if any(s == "splat" and u in splat.VARIANTS for s, u in manifests):
        # the configured Brush's part of the key (none for the stock release, or no Brush here)
        bk = splat.configured_brush_key(proj) or {}
        for s, u in manifests:
            if s == "splat" and u in splat.VARIANTS:
                attempt((s, u), lambda u=u: splat.cache_spec(proj, u, splat.params_for(proj), bk))

    modes = sorted({u for s, u in manifests if s.startswith("mesh_") and u})
    if modes:
        _mesh_checks(proj, modes, manifests, attempt)
    return out


def _mesh_checks(proj: Project, modes: list[str], manifests: dict, attempt: Callable) -> None:
    from turntable2mesh.stages import mesh, scale

    try:
        tools = mesh.tools_record(mesh.openmvs_dir(proj.config))
    except Exception as e:  # noqa: BLE001 - no OpenMVS here: those keys stay unchecked
        log.debug("mesh keys not checked: %s", e)
        tools = None
    for mode in modes:
        if tools is not None:
            try:
                sp = mesh.specs(proj, mesh.params_for(proj, mask_mode=mode), tools)
            except Exception as e:  # noqa: BLE001
                log.debug("mesh[%s] keys not checked: %s", mode, e)
                sp = {}
            for st, s in sp.items():
                if (st, mode) in manifests:
                    attempt((st, mode), s if callable(s) else (lambda s=s: s))
        if (scale.NAME, mode) in manifests:
            sp_scale = scale.params_for(proj)
            attempt((scale.NAME, mode), lambda m=mode, sp=sp_scale: scale.cache_spec(proj, m, sp))


def load_manifests(proj: Project) -> tuple[dict[Key, Manifest], list[dict]]:
    """Readable manifests by unit, and status entries for the unreadable ones."""
    ok: dict[Key, Manifest] = {}
    bad: list[dict] = []
    for p in sorted(proj.manifests_dir.glob("*.json")) if proj.manifests_dir.is_dir() else []:
        try:
            m = Manifest.model_validate_json(p.read_text())
        except (ValidationError, ValueError, OSError) as e:
            bad.append({"stage": p.stem, "unit": None, "state": "unreadable", "checked": False,
                        "error": str(e)[:200]})  # fmt: skip
            continue
        ok[(m.stage, m.unit)] = m
    return ok, bad


def running_states(proj: Project) -> dict[Key, dict]:
    try:
        from turntable2mesh.core.running import running_records

        return {(r["stage"], r["unit"]): r for r in running_records(proj)}
    except Exception:  # noqa: BLE001
        return {}


def unit_states(
    proj: Project,
    manifests: dict[Key, Manifest] | None = None,
    running: dict[Key, dict] | None = None,
) -> dict[Key, UnitState]:
    """Every manifest's unit: done or stale, staleness flowing downstream (see the module doc)."""
    if manifests is None:
        manifests, _ = load_manifests(proj)
    if running is None:
        running = running_states(proj)

    def norm(v) -> tuple[str, str, str, str]:  # (state, kind, effect, words)
        if isinstance(v, tuple):
            return v if len(v) == 4 else (v[0], v[1], "may" if v[1] == "code" else "", v[2])
        if v == "stale":
            return (v, "inputs", "", "its inputs, params or outputs changed")
        return (v, "", "", "")

    checks = {k: norm(v) for k, v in _key_checks(proj, manifests).items()}
    notes: dict[Key, str] = {}
    g = ("group", None)
    kept = confirmed_rings_current(proj)
    if g in checks and checks[g][0] == "stale":
        from turntable2mesh.core.stage import outputs_unchanged

        if group_rules_only(proj, manifests[g]):
            checks[g], notes[g] = ("done", "", "", ""), "confirmed, rules changed"
        elif kept and outputs_unchanged(proj, manifests[g], False):
            checks[g] = ("done", "", "", "")
            notes[g] = "confirmed; its inputs changed since the proposal, the rings didn't"
    aids_kept = kept and ("aids", None) in manifests and not _marker_layout(proj)
    solved = _solved_rings(proj)
    have = set(manifests)
    out: dict[Key, UnitState] = {}

    acc: dict[Key, frozenset[str]] = {}

    def accepted(k: Key) -> frozenset[str]:  # the digests meaning unit k's current data
        if k not in acc:
            acc[k] = accepted_digests(proj, manifests[k])
        return acc[k]

    def resolve(k: Key, stack: tuple[Key, ...] = ()) -> UnitState:
        if k in out:
            return out[k]
        m = manifests[k]
        us = UnitState("done", checked=k in checks, upstream=_upstreams(m, have, solved),
                       note=notes.get(k, ""))  # fmt: skip
        if k in checks and checks[k][0] == "stale":
            if older_code(checks[k][1], checks[k][2]):
                us.older(checks[k][3], checks[k][2])
            else:
                us.stale(checks[k][3], k, checks[k][1], effect=checks[k][2])
        for name, up in us.upstream:
            if us.state == "stale":
                break
            busy = up in running and running[up]["state"] in BUSY
            if up not in manifests:
                us.stale(f"upstream {label(up)} is {'running' if busy else 'not done'}", up,
                         "upstream")  # fmt: skip
            elif up in stack:  # a recorded cycle: never expected; don't recurse
                continue
            elif (ups := resolve(up, (*stack, k))).state == "stale":
                root, rk, re_ = ups.root or up, ups.root_kind, ups.root_effect
                # code reaches here only as a declared fix ("older code" doesn't spread)
                why = {"code": "code fix", "inputs": "inputs changed"}.get(rk, "not done")
                at = "" if root == up else f"; starts at {label(root)}"
                us.stale(f"upstream {label(up)} is stale{at} ({why})", root, "upstream", rk,
                         root_effect=re_ if rk == "code" else "")  # fmt: skip
            elif busy:
                us.stale(f"upstream {label(up)} is running", up, "upstream")
            elif (k not in checks and name != "masks" and name in m.inputs
                  and m.inputs[name] not in accepted(up)):  # fmt: skip
                if k == ("aids", None) and aids_kept:
                    us.note = (f"{label(up)} was re-run since; the confirmed rings don't use a new "
                               "detection (no marker layout)")  # fmt: skip
                    continue
                us.stale(f"inputs changed: upstream {label(up)} was re-run since", k, "inputs")
        if us.state == "done" and k not in checks and "masks" in m.inputs and solved is not None:
            now = digest_set({r: data_digest(proj, manifests[("mask", r)]) for r in solved
                              if ("mask", r) in manifests})  # fmt: skip
            if m.inputs["masks"] not in now.accepted:
                us.stale("inputs changed: the solved rings' masks", k, "inputs")
        out[k] = us
        return us

    for k in manifests:
        resolve(k)
    return out


def project_status(root: Path) -> dict[str, Any]:
    proj = Project.open(root)
    st: dict[str, Any] = {"format": FORMAT, "project": proj.name, "root": str(proj.root),
                          "frames": None, "grouping": {"state": "missing"}}  # fmt: skip
    try:
        from turntable2mesh.stages.ingest import load_frames

        st["frames"] = len(load_frames(proj).frames)
    except (FileNotFoundError, ValidationError, ValueError):
        pass
    try:
        from turntable2mesh.stages import group

        g = group.load_grouping(proj)
        st["grouping"] = {"state": "confirmed" if g.confirmed else "not confirmed",
                          "rings": len(g.rings), "excluded": len(g.excluded)}  # fmt: skip
    except Exception as e:  # noqa: BLE001 - NeedsInput (missing) or GroupError (invalid)
        if proj.grouping_toml.exists():
            st["grouping"] = {"state": "invalid", "error": str(e)[:500]}
    manifests, units = load_manifests(proj)
    running = running_states(proj)
    states = unit_states(proj, manifests, running)
    for k, m in manifests.items():
        s = states[k]
        u = {"stage": m.stage, "unit": m.unit, "state": s.state, "checked": s.checked,
             "finished": m.finished, "duration_s": m.duration_s,
             "warnings": m.warnings}  # fmt: skip
        if s.note:
            u["note"] = s.note
        if s.state == OLDER:
            u["reason"] = s.reason
            u["reason_kind"] = "code"
            u["code_effect"] = s.effect
        if s.state == "stale":
            u["reason"] = s.reason
            u["reason_kind"] = s.kind
            u["stale_from"] = label(s.root) if s.root else None
            u["stale_from_kind"] = s.root_kind or None
            if s.kind == "code":
                u["code_effect"] = s.effect
            if s.root_kind == "code":
                u["stale_from_effect"] = s.root_effect
        if k in running:
            u["state"] = running[k]["state"]
            u["running"] = _running_view(running[k])
        units.append(u)
    for k, r in running.items():
        if k not in manifests:
            units.append({"stage": k[0], "unit": k[1], "state": r["state"], "checked": False,
                          "running": _running_view(r)})  # fmt: skip
    st["units"] = units
    from turntable2mesh.core.outputs import outputs

    st["outputs"] = outputs(proj.root)  # what the project made, one entry per export folder
    return st


def _running_view(r: dict) -> dict:
    keep = ("pid", "started", "step", "step_started", "log", "status", "error", "finished")
    return {k: r[k] for k in keep if k in r}
