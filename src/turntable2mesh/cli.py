"""CLI entry point: the `turntable2mesh` command (short `t2m`). Design: docs/DESIGN.md.

Exit codes: 0 ok, 1 error, 2 a gate failed, 3 needs input (grouping, prompts).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from turntable2mesh import __version__

app = typer.Typer(
    help="turntable2mesh: turntable photos in, clean 3D out. Turntable photo sets → masked, "
    "solved COLMAP projects, Gaussian splats, textured meshes and export packages.",
    # help text is plain: settings such as [params.mesh] must print as written, not as markup
    rich_markup_mode=None,
)
log = logging.getLogger("turntable2mesh.cli")

EXIT_ERROR, EXIT_GATE, EXIT_NEEDS_INPUT = 1, 2, 3


@app.callback()
def main(
    ctx: typer.Context,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging")] = False,
    events: Annotated[
        str | None,
        typer.Option(
            "--events",
            metavar="FILE|-",
            help="Also write JSON-lines events (start, progress, finish, error, cancelled) to "
            "FILE, or to stdout with '-' (the usual output then goes to stderr).",
        ),
    ] = None,
    code_changes: Annotated[
        str | None,
        typer.Option(
            "--code-changes",
            metavar="run|skip",
            help="Units stale only because the code changed, with no output change expected: "
            "re-run them (default for single stage commands) or skip them (default for `run`)",
        ),
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option(
            "--include",
            metavar="UNIT",
            help="With skip: run this unit anyway, e.g. 'export[fullres]' (repeatable)",
        ),
    ] = None,
) -> None:
    """turntable2mesh command line (`turntable2mesh`, short `t2m`)."""
    import sys

    from turntable2mesh.core import cancel
    from turntable2mesh.core import events as ev
    from turntable2mesh.core.logs import setup_console

    ev.configure(events)  # also TURNTABLE2MESH_EVENTS; off when neither is set
    from turntable2mesh.core.stage import set_code_changes

    try:
        set_code_changes(code_changes, include)
    except ValueError as e:
        raise _fail(str(e)) from e
    setup_console(verbose)
    cancel.install()  # SIGTERM: stop child programs, write no finished manifest, exit 143
    ev.emit("command", command=ctx.invoked_subcommand, argv=sys.argv[1:])


@app.command()
def version() -> None:
    """Print the turntable2mesh version."""
    typer.echo(__version__)


@app.command()
def doctor() -> None:
    """Check COLMAP, ExifTool, GPUs, PyTorch and SAM 2. Exit code 1 if anything fails."""
    from turntable2mesh.doctor import format_checks, run_all

    checks = run_all()
    typer.echo(format_checks(checks))
    if not all(c.ok for c in checks if c.affects_exit):
        raise typer.Exit(1)


def _fail(msg: str, code: int = EXIT_ERROR) -> typer.Exit:
    from turntable2mesh.core import events

    typer.secho(msg, fg=typer.colors.RED, err=True)
    events.emit("error", kind="command", msg=msg[:2000], exit_code=code)
    return typer.Exit(code)


def _open(project_dir: Path, command: str, verify: bool = False, log: bool = True,
          rings: list[str] | None = None, undo: bool = False):  # fmt: skip
    """Open a project, log to its reports folder (unless `log` is False: read-only listings),
    and refuse if an original changed."""
    from turntable2mesh.core import pipeline
    from turntable2mesh.core.logs import add_project_log
    from turntable2mesh.core.project import Project, ProjectError
    from turntable2mesh.core.sources import SourceChanged, verify_sources

    try:
        project = Project.open(project_dir)
    except ProjectError as e:
        raise _fail(str(e)) from e
    pipeline.set_target(command)  # "missing stage" texts list this command's whole chain
    if log:
        add_project_log(project.reports_dir, command)
    if project.sources_json.exists():
        try:
            verify_sources(project, full=verify)
        except SourceChanged as e:
            raise _fail(str(e)) from e
    _picker_guard(project, command, rings, undo)
    return project


def _anchors_left(proj) -> None:
    """Say which rings still need anchor clicks when the picker closes."""
    from turntable2mesh.core import prompts as P
    from turntable2mesh.stages.group import load_grouping

    rings = [r.id for r in load_grouping(proj).rings]
    left = P.missing(proj, rings)
    typer.secho(P.remaining_text(proj, rings), fg=typer.colors.YELLOW if left else None)


def _picker_guard(project, command: str, rings: list[str] | None, undo: bool) -> None:
    """Refuse a job that would write or read a ring's masks while a picker or per-frame cut
    holds that ring (core/picker_lock.py; stale records are cleared and reported). `rings`:
    the rings the command names (--ring), None = every ring."""
    from turntable2mesh.core import picker_lock

    if command not in picker_lock.RING_JOBS | picker_lock.PROJECT_JOBS | {"prompt"}:
        return
    if command == "prompt" and not undo:
        return  # a picker window: picker_lock.hold() decides
    job = [command, *[a for r in rings or [] for a in ("--ring", r)]]
    job += ["--undo"] if undo else []
    why = picker_lock.check_job(project, job)
    if why:
        raise _fail(why)


def _project_root(folder: Path, project: Path | None) -> Path:
    from turntable2mesh.core.config import load_config

    if project is not None:
        return project.expanduser().resolve()
    root = load_config().get("paths", {}).get("projects_root")
    if not root:
        raise _fail("no --project given and no [paths] projects_root in the user config")
    return (Path(root).expanduser() / folder.resolve().name).resolve()


def _report(res) -> None:
    from turntable2mesh.core.durations import fmt_duration

    status = {"cached": "up to date",
              "skipped": "skipped (code changed, no output change expected)"}.get(
        res.status, f"done in {fmt_duration(res.duration_s)}")  # fmt: skip
    if res.status == "skipped" and res.summary.get("skip_reason"):
        typer.echo(f"{res.stage}: {res.summary['skip_reason']}")  # warnings repeat it: no list
        return
    typer.echo(f"{res.stage}: {status}")
    for k, v in res.summary.items():
        typer.echo(f"  {k}: {v}")
    for w in res.warnings:
        typer.secho(f"  warning: {w}", fg=typer.colors.YELLOW)


ProjectArg = Annotated[Path, typer.Argument(help="Project folder")]
Workers = Annotated[int | None, typer.Option(help="CPU worker processes (0 = in-process)")]
Force = Annotated[bool, typer.Option(help="Re-run even if cached")]
GpuOpt = Annotated[
    str | None,
    typer.Option(help="GPU index (default: GPU 0, or HIP_VISIBLE_DEVICES / [gpu] default)"),
]
DiameterOpt = Annotated[
    str | None,
    typer.Option(
        "--turntable-diameter",
        help='Turntable diameter with a unit, e.g. "7.5 in" or "190.5 mm" (saved in '
        "project.toml [turntable] diameter)",
    ),
]


def _diameter(proj, text: str | None) -> None:
    """Store a --turntable-diameter given on the command line, then say what the project
    has (a run without one goes ahead: the no-aids path needs no scale)."""
    try:
        d = proj.set_turntable_diameter(text) if text else proj.turntable_diameter()
    except ValueError as e:
        raise _fail(str(e)) from e
    if d:
        typer.echo(f"turntable diameter: {d['mm']:g} mm (entered as {d['text']})")
    else:
        typer.echo("turntable diameter: not set (fine without aids; no real-world scale)")


@app.command()
def prepare(
    folder: Annotated[Path, typer.Argument(help="Photo folder (only ever read)")],
    project: Annotated[
        Path | None, typer.Option(help="Project folder (default: projects_root/<name>)")
    ] = None,
    copy: Annotated[bool, typer.Option("--copy", help="Copy originals into 00_source/")] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Accept the proposed grouping (never prompts)")
    ] = False,
    gpu: GpuOpt = None,
    force: Force = False,
    workers: Workers = None,
    turntable_diameter: DiameterOpt = None,
) -> None:
    """Ingest, group and make frame-0 previews for a photo folder, then stop for review."""
    from turntable2mesh.core.logs import add_project_log
    from turntable2mesh.core.project import Project, ProjectError
    from turntable2mesh.core.sources import SourceChanged, build_sources
    from turntable2mesh.stages import ingest

    folder = folder.expanduser().resolve()
    root = _project_root(folder, project)
    try:
        if Project.is_project(root):
            proj = _open(root, "prepare")
            if proj.source_folder != folder:
                raise _fail(f"{root} belongs to another photo folder: {proj.source_folder}")
        else:
            proj = Project.create(root, folder, copy=copy)
            add_project_log(proj.reports_dir, "prepare")
        if not proj.sources_json.exists():
            build_sources(proj, copy=copy)
        typer.echo(f"project: {proj.root}")
        _diameter(proj, turntable_diameter)
        _report(ingest.run(proj, force=force, workers=workers))
    except (ProjectError, SourceChanged, FileNotFoundError, ValueError) as e:
        raise _fail(str(e)) from e
    gpu_n = _backdrop(proj, gpu, force)  # per frame, independent of the grouping
    _aids(proj, force)  # chart frames and markers, per frame (DESIGN.md §4.2)
    _group_and_confirm(proj, yes=yes, force=force, regroup=False)
    _previews_and_prompts_check(proj, gpu_n, force)


def _gpu(proj, gpu: str | None) -> int:
    from turntable2mesh.gpu.devices import GpuError, resolve_gpu

    cfg = proj.config.get("gpu", {})
    try:
        idx, why = resolve_gpu(
            gpu, float(cfg.get("min_free_vram_gb", 8)), config_default=cfg.get("default")
        )
    except GpuError as e:
        raise _fail(str(e)) from e
    from turntable2mesh.gpu.devices import gpu_label

    typer.echo(f"{gpu_label(idx)}: {why}")
    return idx


def _previews_and_prompts_check(proj, gpu_n: int, force: bool) -> None:
    """Frame-0 previews; stop (exit 3) until every ring has prompts."""
    from turntable2mesh.core import prompts as P
    from turntable2mesh.gpu.runner import GpuTaskError
    from turntable2mesh.stages import previews
    from turntable2mesh.stages.group import load_grouping

    try:
        _report(previews.run(proj, gpu_n, force=force))
    except GpuTaskError as e:
        raise _fail(str(e)) from e
    sheet = previews.out_dir(proj) / "sheet.jpg"
    typer.echo(f"frame-0 previews: {sheet}")
    missing = P.missing(proj, [r.id for r in load_grouping(proj).rings])
    if missing:
        typer.secho(
            f"prompts needed for {len(missing)} ring(s): {', '.join(missing)}\n"
            f"next: turntable2mesh prompt {proj.root}   (opens the picker; prompts are never "
            "accepted automatically)",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(EXIT_NEEDS_INPUT)
    typer.echo(f"all rings have prompts. next: turntable2mesh mask {proj.root}")


def _backdrop(proj, gpu: str | None, force: bool) -> int:
    from turntable2mesh.core.stage import StageError
    from turntable2mesh.gpu.runner import GpuTaskError
    from turntable2mesh.ml.registry import WeightsError
    from turntable2mesh.stages import backdrop

    gpu_n = _gpu(proj, gpu)
    try:
        res = backdrop.run(proj, gpu=gpu_n, force=force)
    except (GpuTaskError, WeightsError, StageError) as e:
        raise _fail(str(e)) from e
    _report(res)
    return gpu_n


def _aids(proj, force: bool) -> None:
    from turntable2mesh.aids.markers import LayoutError
    from turntable2mesh.stages import aids

    try:
        _report(aids.run(proj, force=force))
    except LayoutError as e:
        raise _fail(f"marker layout: {e}") from e


@app.command("aids")
def aids_cmd(project: ProjectArg, force: Force = False) -> None:
    """Detect capture aids in every frame: colour chart frames and ArUco markers
    (-> 50_reports/aids/). `prepare` runs it; re-run `group` afterwards to classify."""
    _aids(_open(project, "aids"), force)


def _group_and_confirm(proj, yes: bool, force: bool, regroup: bool) -> None:
    """Run grouping, install the proposal, stop (exit 3) until the grouping is confirmed."""
    from turntable2mesh.stages import group

    _report(group.run(proj, force=force or regroup))
    state = group.install_proposal(proj, regroup=regroup)
    typer.echo(f"grouping.toml: {state}")
    try:
        g = group.confirm(proj) if yes else group.load_grouping(proj)
    except group.GroupError as e:
        raise _fail(f"grouping.toml: {e}") from e
    for r in g.rings:
        span = f"{r.frames[0]}-{r.frames[-1]}" if len(r.frames) > 1 else r.frames[0]
        typer.echo(f"  {r.id:<10} {r.mode:<5} {len(r.frames):>3} frames  {span}")
    if g.excluded:
        typer.echo(f"  excluded: {', '.join(g.excluded)}")
    if g.unassigned:
        typer.secho(
            f"  not in any ring (treated as excluded): {', '.join(g.unassigned)}",
            fg=typer.colors.YELLOW,
        )
    if not g.confirmed:
        sheet = proj.rel(group.report_dir(proj) / "sheet.jpg")
        typer.secho(
            f"review {proj.grouping_toml} (contact sheet: {sheet}); then set "
            "confirmed = true, or re-run with --yes to accept it as proposed",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(EXIT_NEEDS_INPUT)
    typer.echo("grouping confirmed")


@app.command("group")
def group_cmd(
    project: ProjectArg,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm the grouping")] = False,
    regroup: Annotated[
        bool, typer.Option(help="Replace grouping.toml with a new proposal (backs it up)")
    ] = False,
    force: Force = False,
) -> None:
    """Propose rings (or re-check an edited grouping.toml) and confirm them."""
    proj = _open(project, "group")
    _group_and_confirm(proj, yes=yes, force=force, regroup=regroup)


@app.command("group-edit")
def group_edit_cmd(
    project: ProjectArg,
    action: Annotated[
        str,
        typer.Argument(
            help="merge | split | exclude | include | plate | unplate | rename | relabel | undo"
        ),
    ],
    names: Annotated[
        list[str] | None,
        typer.Argument(
            help="merge: two rings; split: ring and the frame the new ring starts at; rename: "
            "ring and its new name; relabel: nothing (A, B, C… in shooting order) or old and new "
            "placement letter; the others: one frame"
        ),
    ] = None,
    ring: Annotated[
        str | None,
        typer.Option(help="include / plate / unplate: the ring (default: the ring next to it)"),
    ] = None,
    reason: Annotated[
        str | None,
        typer.Option(help="exclude: why (shown on the Groups screen); unplate: exclude it instead"),
    ] = None,
    new_id: Annotated[str | None, typer.Option(help="split: the new ring's id")] = None,
    confirm: Annotated[
        bool,
        typer.Option(
            "--confirm",
            help="Go ahead with an edit that needs your say-so (clicks that "
            "won't be used any more; rings recorded at different heights that look "
            "alike)",
        ),
    ] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Say what would change")] = False,
) -> None:
    """Edit grouping.toml (keeps its comments, backs it up, re-checks; the grouping then needs
    confirming again). Clicks stay on their photos (keyed by photo; old click files are converted
    first, with backups). Rings shot from different camera heights can't be merged; rings recorded
    apart whose photos look alike need --confirm, as does a merge of rings that look like
    different placements. `undo` puts back the last edit (again: the one before it), when the
    files it changed haven't changed since."""
    from turntable2mesh.stages import group_edit as GE

    proj = _open(project, "group-edit", log=not dry_run)
    if action == "undo":
        last = GE.last_undoable(proj)
        if dry_run:
            typer.echo(f"would undo: {last['message']}" if last else "nothing to undo")
            return
        try:
            res = GE.undo(proj)
        except GE.GroupError as e:
            raise _fail(str(e)) from e
        typer.echo(f"undone: {res['message']}")
        for f in res["files"]:
            typer.echo(f"  {f}")
        _group_and_confirm(proj, yes=False, force=False, regroup=False)
        return
    try:
        ed = GE.plan(proj, action, names or [], ring=ring, reason=reason, new_id=new_id)
    except GE.GroupError as e:
        raise _fail(str(e)) from e
    typer.echo(ed.message)
    for q in ed.checks:
        typer.secho(f"  {q}", fg=typer.colors.YELLOW)
    for m in ed.moves + ed.parked:
        typer.echo(f"  {m}")
    if dry_run:
        return
    try:
        res = GE.apply(proj, ed, confirm=confirm)
    except GE.GroupError as e:
        raise _fail(str(e)) from e
    typer.echo(f"grouping.toml saved (old file: {res['backup']})")
    for r in res["converted"]:
        typer.echo(f"  {r}: click files converted to photo keys (old files kept)")
    for m in res["clicks"]:
        typer.echo(f"  updated {m}")
    _group_and_confirm(proj, yes=False, force=False, regroup=False)


@app.command("convert-clicks")
def convert_clicks_cmd(
    project: ProjectArg,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Say what would change")] = False,
) -> None:
    """Convert the click and cut files to photo keys (format 2), so no change of a ring's frames
    can move a click onto another photo. Old files are kept as <name>.format1-<time>; the masks'
    keys are checked unchanged."""
    from turntable2mesh.core import click_format

    proj = _open(project, "convert-clicks", log=not dry_run)
    try:
        rows = click_format.convert(proj, dry_run=dry_run)
    except ValueError as e:
        raise _fail(str(e)) from e
    for r in rows:
        key = "" if r.same_key else "   mask key changes"
        typer.echo(f"  {r.ring:<10} prompts: {r.prompts:<14} cuts: {r.cuts:<14}{key}")
        for n in r.notes:
            typer.secho(f"    {n}", fg=typer.colors.YELLOW)
    if any(not r.same_key for r in rows):
        raise typer.Exit(EXIT_ERROR)


@app.command("ingest")
def ingest_cmd(
    project: ProjectArg,
    force: Force = False,
    verify: Annotated[bool, typer.Option(help="Re-hash originals and outputs")] = False,
    workers: Workers = None,
) -> None:
    """Re-run ingest on an existing project."""
    from turntable2mesh.stages import ingest

    proj = _open(project, "ingest", verify=verify)
    _report(ingest.run(proj, force=force, verify=verify, workers=workers))


@app.command("backdrop")
def backdrop_cmd(project: ProjectArg, gpu: GpuOpt = None, force: Force = False) -> None:
    """BiRefNet backdrop masks for every frame (GPU, in a worker process)."""
    _backdrop(_open(project, "backdrop"), gpu, force)


@app.command("previews")
def previews_cmd(project: ProjectArg, gpu: GpuOpt = None, force: Force = False) -> None:
    """Frame-0 previews of every ring (three-color overlay, with the current prompts)."""
    proj = _open(project, "previews")
    _previews_and_prompts_check(proj, _gpu(proj, gpu), force)


@app.command("prompt")
def prompt_cmd(
    project: ProjectArg,
    ring: Annotated[str | None, typer.Option(help="Start at this ring")] = None,
    gpu: GpuOpt = None,
    correct: Annotated[
        bool,
        typer.Option(
            "--correct",
            help="Correction mode: click, lasso or cut on any non-anchor frame; saving "
            "re-masks the ring (propagation window) and shows before / after",
        ),
    ] = False,
    frame_cut: Annotated[
        bool,
        typer.Option(
            "--frame-cut",
            help="Per-frame cut: lasso pixels out of one frame's mask, no SAM 2 re-propagation "
            "(needs --ring; cut only, preview, undo with --undo). Every lasso is a pen: drag "
            "for freehand, click for straight edges; close on the first point, double-click "
            "or Enter; Backspace removes the last point, Esc drops the open shape",
        ),
    ] = False,
    frame: Annotated[
        int | None,
        typer.Option(help="Correction / frame-cut mode: start at this frame of the ring"),
    ] = None,
    undo: Annotated[
        str | None,
        typer.Option(
            "--undo",
            help="Undo a picker save: 'latest' or a save id (see --saves); restores its "
            "snapshot and verifies every file by hash",
        ),
    ] = None,
    list_saves: Annotated[
        bool, typer.Option("--saves", help="List the picker saves that can be undone")
    ] = False,
) -> None:
    """Open the editor (the app's Fix page) at a ring and frame: anchor clicks and lassos, with
    --correct any frame after a run, with --frame-cut a per-frame cut. --undo / --saves need no
    window."""

    proj = _open(project, "prompt", log=not (list_saves and not undo),
                 undo=bool(undo))  # --saves only reads  # fmt: skip
    if list_saves or undo:
        from turntable2mesh.picker import correction as C
        from turntable2mesh.picker import saves as S

        if list_saves:
            for r in S.list_saves(proj):
                state = f"undone {r['undone']}" if r.get("undone") else "can be undone"
                typer.echo(f"{r['save_id']}  {r['time']}  {r['action']}  ({state})")
            if not undo:
                return
        from turntable2mesh.core.editlog import EditLog

        elog = EditLog(proj.reports_dir, "undo")
        try:
            rec = C.undo_save(proj, undo)
        except ValueError as e:
            elog.event("undo_refused", requested=undo, reason=str(e))
            raise _fail(str(e)) from e
        elog.event("undo_save", ring=rec["ring"], frame=rec.get("frame"), save_id=rec["save_id"])
        typer.echo(f"undid {rec['save_id']}: {len(rec['before'])} files restored, verified by hash")
        return
    if frame_cut and ring is None:
        raise _fail("--frame-cut needs --ring")
    try:
        import PySide6  # noqa: F401
    except ImportError as e:
        raise _fail("the editor needs PySide6: uv sync --group app") from e
    from turntable2mesh.app.main import build

    # the Fix page at that ring and frame (the old picker windows are retired, 2026-11-22): the
    # clicks tool for anchors and corrections, the per-frame cut for --frame-cut; each edit takes
    # the ring's lock when it starts, as in the app
    tool = "framecut" if frame_cut else "clicks"
    qapp, win = build(proj.root)
    win.show()
    win.open_fix(ring, frame or 0, tool)
    qapp.exec()
    if not (correct or frame_cut):
        _anchors_left(proj)


@app.command("mask")
def mask_cmd(
    project: ProjectArg,
    ring: Annotated[list[str] | None, typer.Option(help="Only these rings")] = None,
    gpu: GpuOpt = None,
    force: Force = False,
    replace_held: Annotated[
        bool,
        typer.Option(
            "--replace-held",
            help="With added photos: re-mask even when that covers every ring the solve holds "
            "(the solve then needs --resolve). Held rings are backed up first either way.",
        ),
    ] = False,
) -> None:
    """SAM 2 object masks per ring, cleanup, QA (a)/(b), contact sheets, COLMAP masks."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.gpu.runner import GpuTaskError
    from turntable2mesh.ml.registry import WeightsError
    from turntable2mesh.stages import mask

    proj = _open(project, "mask", rings=ring)
    try:
        results = mask.run(proj, _gpu(proj, gpu), rings=ring, force=force,
                           replace_held=replace_held)  # fmt: skip
    except NeedsInput as e:
        raise _fail(str(e), EXIT_NEEDS_INPUT) from e
    except (GpuTaskError, WeightsError) as e:
        raise _fail(str(e)) from e
    for res in results:
        s = res.summary
        state = {"cached": "up to date", "skipped": "older code"}.get(res.status, "done")
        flags = f"(a) {s.get('flag_a')}  (b) {s.get('flag_b')}"
        tt = "" if s.get("turntable_ok", True) else f"  [(a) unavailable: {s['turntable_note']}]"
        typer.echo(f"{res.unit:<10} {state:<10} {flags}{tt}")
    typer.echo(f"contact sheets: {proj.reports_dir / 'masks'}/<ring>/contact_sheet.jpg")


def _solve_error(e: Exception) -> typer.Exit:
    from turntable2mesh.core.stage import NeedsInput

    return _fail(str(e), EXIT_NEEDS_INPUT if isinstance(e, NeedsInput) else EXIT_ERROR)


@app.command("solve")
def solve_cmd(
    project: ProjectArg,
    force: Force = False,
    resolve: Annotated[
        bool,
        typer.Option(
            "--resolve",
            help="With added photos: solve every frame from scratch instead of registering the "
            "new ones into the last solve (can lose the thin links between rings)",
        ),
    ] = False,
    fresh: Annotated[
        bool,
        typer.Option(
            "--fresh",
            help="Redo everything: no resume from the last run's kept database and seed outputs "
            "(a re-run resumes on its own when they still match by hash)",
        ),
    ] = False,
) -> None:
    """Masked COLMAP solve (CPU SIFT, adaptive low-texture mode, exhaustive matching). With
    photos added (`add`): registers the new frames into the last solve, old frames held. After a
    crash or a forced re-run, a multi-start solve resumes from its kept database and seed outputs
    when they still match by hash."""
    from turntable2mesh.colmap.tool import ColmapError
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import solve

    proj = _open(project, "solve")
    try:
        _report(solve.run(proj, force=force, resolve=resolve, fresh=fresh))
    except (NeedsInput, ColmapError) as e:
        raise _solve_error(e) from e


@app.command("add")
def add_cmd(
    project: ProjectArg,
    folder: Annotated[Path, typer.Argument(help="Folder with the photos to add (only ever read)")],
    rings_from: Annotated[
        Path | None,
        typer.Option(
            "--rings-from",
            help="Take the added photos' rings from another project: its folder or its "
            "grouping.toml, either way with its anchor clicks and cuts for those rings (stored "
            "by photo). A grouping file outside a project folder (e.g. an edited proposed.toml) "
            "brings the rings only; place their anchors with `prompt`.",
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", help="Append the rings proposed for the added photos")
    ] = False,
    copy: Annotated[bool, typer.Option("--copy", help="Copy the added originals")] = False,
    gpu: GpuOpt = None,
    workers: Workers = None,
) -> None:
    """Add photos (another session's rings) to a solved project: the new frames are decoded
    like the rest, masked, and registered into the existing model with every earlier pose,
    proxy, mask, click and cut held. Then: `turntable2mesh run` for the outputs. Exit 3 when
    rings or anchors are needed first (run the same command again afterwards)."""
    from turntable2mesh.colmap.tool import ColmapError
    from turntable2mesh.core.sources import AddRefused, SourceChanged
    from turntable2mesh.core.stage import NeedsInput, StageError
    from turntable2mesh.gpu.runner import GpuTaskError
    from turntable2mesh.ml.registry import WeightsError
    from turntable2mesh.stages import add as A

    proj = _open(project, "add")
    gpu_n = _gpu(proj, gpu)
    try:
        res = A.run_add(proj, folder, gpu_n, rings_from=rings_from, yes=yes, copy=copy,
                        workers=workers)  # fmt: skip
    except NeedsInput as e:
        raise _fail(str(e), EXIT_NEEDS_INPUT) from e
    except (AddRefused, SourceChanged, StageError, ColmapError, GpuTaskError, WeightsError,
            FileNotFoundError, ValueError) as e:  # fmt: skip
        raise _fail(str(e)) from e
    for ln in res.lines:
        typer.echo(ln)
    if res.needs_input:
        raise _fail(res.needs_input, EXIT_NEEDS_INPUT)
    report = A.report_dir(proj)
    typer.echo(f"report: {report}")
    if not res.report.get("gate", {}).get("pass"):
        raise _fail("gate FAILED after the add (see 50_reports/gate.json)", EXIT_GATE)
    for ln in A.next_steps(proj, res.report):
        typer.secho(ln, fg=typer.colors.GREEN)


@app.command("validate")
def validate_cmd(project: ProjectArg, force: Force = False) -> None:
    """Gates on the solve (docs/DESIGN.md §4.7) -> 50_reports/gate.json. Exit code 2 if a gate
    fails."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import validate

    proj = _open(project, "validate")
    try:
        res = validate.run(proj, force=force)
    except NeedsInput as e:
        raise _solve_error(e) from e
    _report(res)
    if not res.summary.get("gate", {}).get("pass"):
        raise _fail("gate FAILED (see 50_reports/gate.json)", EXIT_GATE)
    typer.secho("gate passed", fg=typer.colors.GREEN)


@app.command("audit")
def audit_cmd(project: ProjectArg, force: Force = False) -> None:
    """Post-solve mask audit (QA check c, leave-one-out) -> 50_reports/audit/."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import audit

    proj = _open(project, "audit")
    try:
        res = audit.run(proj, force=force)
    except NeedsInput as e:
        raise _solve_error(e) from e
    _report(res)


@app.command("flags")
def flags_cmd(project: ProjectArg, force: Force = False) -> None:
    """Flag list: frames that need a human, by harm to the outputs. A turntable
    kept, B coverage hole (both flagged), C one-frame drop (information only)
    -> 50_reports/flags/ (index.html, flags.csv)."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import flags

    proj = _open(project, "flags")
    try:
        res = flags.run(proj, force=force)
    except NeedsInput as e:
        raise _solve_error(e) from e
    except RuntimeError as e:
        raise _fail(str(e)) from e
    _report(res)
    typer.echo(f"  page: {flags.report_dir(proj) / 'index.html'}")


@app.command("autofix")
def autofix_cmd(project: ProjectArg, gpu: GpuOpt = None, force: Force = False) -> None:
    """Audit -> automatic SAM 2 corrections -> re-mask -> re-solve, at most 2 rounds, with
    check (b) after each correction and rollback (docs/DESIGN.md §4.7). Exit 2 if the gate fails."""
    from turntable2mesh.colmap.tool import ColmapError
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.gpu.runner import GpuTaskError
    from turntable2mesh.ml.registry import WeightsError
    from turntable2mesh.stages import autofix, validate

    proj = _open(project, "autofix")
    try:
        _report(autofix.run(proj, _gpu(proj, gpu), force=force))
    except (NeedsInput, ColmapError) as e:
        raise _solve_error(e) from e
    except (GpuTaskError, WeightsError) as e:
        raise _fail(str(e)) from e
    if not validate.run(proj).summary.get("gate", {}).get("pass"):
        raise _fail("gate FAILED (see 50_reports/gate.json)", EXIT_GATE)


def _ring_frames_arg(item: str) -> list[tuple[str, int]]:
    """RING:FRAME or RING:F1,F2,... -> [(ring, frame)]. Every item is checked before any
    decision is made."""
    ring, _, frames = item.rpartition(":")
    try:
        out = [(ring, int(f)) for f in frames.split(",") if f.strip()]
    except ValueError:
        out = []
    if not ring or not out:
        raise ValueError(f"{item!r}: expected RING:FRAME or RING:F1,F2,... (e.g. B_mid:2,3,4)")
    return out


@app.command("review")
def review_cmd(
    project: ProjectArg,
    accept: Annotated[
        list[str] | None,
        typer.Option(help="RING:FRAME or RING:F1,F2,... to accept (repeatable)"),
    ] = None,
    reject: Annotated[
        list[str] | None,
        typer.Option(help="RING:FRAME or RING:F1,F2,... to reject (repeatable)"),
    ] = None,
    sheet: Annotated[
        bool,
        typer.Option(
            "--sheet",
            help="Write an HTML page of every pending item, with the commands to copy "
            "(50_reports/review/index.html)",
        ),
    ] = False,
) -> None:
    """Frames autofix sent to review: candidates rolled back for gaining turntable-rim pixels,
    and frames whose clicks near the turntable weren't placed. Without options, lists them
    (sheet: 50_reports/autofix/review_sheet*.jpg). Accepting a candidate puts its correction
    back; the next `turntable2mesh run` applies it."""
    from turntable2mesh.core.editlog import EditLog
    from turntable2mesh.stages import autofix

    proj = _open(project, "review")
    elog = EditLog(proj.reports_dir, "review", prefix="review")  # one line per decision
    try:
        todo = [(x, True) for x in accept or []] + [(x, False) for x in reject or []]
        todo = [(ring, f, ok) for x, ok in todo for ring, f in _ring_frames_arg(x)]
        for ring, frame, ok in todo:
            try:
                r = autofix.decide(proj, ring, frame, ok)
            except ValueError as e:
                elog.event("decision_refused", ring=ring, frame=frame, accept=ok, reason=str(e))
                raise
            elog.event(
                "decision",
                ring=ring,
                frame=frame,
                accept=ok,
                status=r["status"],
                kind=r.get("kind"),
            )
            typer.echo(f"{r['status']}: {ring} frame {frame}")
    except ValueError as e:
        raise _fail(str(e)) from e
    if sheet:
        from turntable2mesh.qa import review_page

        page, n = review_page.write(proj)
        typer.echo(f"review page ({n} pending): {page}")
        return
    items = autofix.review_items(proj)
    pending = [r for r in items if r["status"] == "pending"]
    for r in pending:
        if r.get("candidate"):
            what = f"candidate +{r['rim_gain_px']} px in the turntable rim"
        elif r["kind"] == autofix.OUTSIDE_KIND:
            what = (
                f"changed {r['changed_px']} px by the correction on frame {r['edit_frame']} "
                f"(outside its window: {r['cause']}); --accept keeps it"
            )
        else:
            what = f"{len(r.get('clicks_not_placed', []))} click(s) near the turntable not placed"
        fix = not r.get("corrections") and r["kind"] != autofix.OUTSIDE_KIND
        acc = "  (fix in the picker: turntable2mesh prompt --correct)" if fix else ""
        prev = autofix.previously_text(r)
        prev = f"  [{prev}]" if prev else ""
        typer.echo(f"{r['ring']}:{r['frame']}  {r.get('stem', '')}  {what}{acc}{prev}")
    typer.echo(f"{len(pending)} pending, {len(items) - len(pending)} decided")


@app.command("fullres")
def fullres_cmd(project: ProjectArg, force: Force = False, workers: Workers = None) -> None:
    """Full-resolution export of the solved model: originals re-decoded at
    full size with the set-wide colour, scaled intrinsics, and an undistorted PINHOLE copy
    (60_exports/fullres/)."""
    from turntable2mesh.colmap.tool import ColmapError
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.exporters import fullres

    proj = _open(project, "fullres")
    try:
        _report(fullres.run(proj, force=force, workers=workers))
    except (NeedsInput, ColmapError, RuntimeError) as e:
        raise _solve_error(e) from e


@app.command("splat")
def splat_cmd(
    project: ProjectArg,
    variant: Annotated[
        str | None,
        typer.Option(
            help="masks, rgba, or both (trained one after the other); default: the project's"
            " [params.splat] variant, else both"
        ),
    ] = None,
    gpu: Annotated[int, typer.Option(help="GPU index for Brush (Vulkan)")] = 0,
    brush: Annotated[
        str | None, typer.Option(help="Brush binary (default: [binaries] brush in the config)")
    ] = None,
    force: Force = False,
) -> None:
    """Brush splats from the full-resolution export, in the masks-folder and
    transparent-RGBA variants, scored on views left out of training, with side-by-side turntable
    views (50_reports/splat/) once both exist."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import splat

    proj = _open(project, "splat")
    try:
        variant = variant or splat.default_variant(proj)
        todo = splat.VARIANTS if variant == "both" else (variant,)
        for v in todo:
            _report(splat.run(proj, v, gpu, brush=brush, force=force))
    except (NeedsInput, RuntimeError, ValueError) as e:
        raise _fail(str(e)) from e
    if all((splat.out_dir(proj, v) / "result.json").exists() for v in splat.VARIANTS):
        # the splats are made and recorded by now: a comparison sheet problem is a warning only
        try:
            sheets = splat.compare(proj, splat.params_for(proj))
        except Exception as e:  # noqa: BLE001
            typer.secho(f"  comparison sheets not made: {e}", fg=typer.colors.YELLOW)
            return
        for s in sheets["turntable_sheets"] + sheets["heldout_sheets"]:
            typer.echo(f"  sheet: {s}")
        if any(sheets["only"].values()):
            typer.echo(
                f"  compared on the {sheets['shared_views']} turntable views both variants "
                f"have (only masks: {len(sheets['only']['masks'])}, only rgba: "
                f"{len(sheets['only']['rgba'])}; one variant was made before the rings "
                "changed)"
            )


@app.command("mesh")
def mesh_cmd(
    project: ProjectArg,
    mode: Annotated[
        str | None,
        typer.Option(
            help="Mask mode (default: [params.mesh] mask_mode, else nearest); the "
            "full-res export must have been made with it"
        ),  # fmt: skip
    ] = None,
    detach: Annotated[
        bool, typer.Option(help="Start in the background and return; follow with `status`")
    ] = False,
    ram_margin: Annotated[
        float | None,
        typer.Option(
            "--ram-margin",
            min=1.0,
            help="Start each OpenMVS stage only with its predicted peak x this much RAM free "
            "(default [params.mesh] ram_margin, 1.10); e.g. 1.0 to start on the prediction alone",
        ),
    ] = None,
    log_file: Annotated[str | None, typer.Option("--log", hidden=True)] = None,
    wait_ram: Annotated[bool, typer.Option("--wait-ram", hidden=True)] = False,
    force: Force = False,
) -> None:
    """Textured mesh with OpenMVS on the CPU: import, densify (masks honoured),
    reconstruct, optional refine, texture -> 60_exports/mesh-openmvs/<mode>/ and latest.json.
    OpenMVS is found through [binaries] openmvs_dir or TURNTABLE2MESH_OPENMVS."""
    import subprocess
    import sys

    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import mesh

    proj = _open(project, "mesh")
    over: dict = {"mask_mode": mode} if mode else {}
    if ram_margin is not None:
        over["ram_margin"] = ram_margin
    p = mesh.params_for(proj, **over)
    try:
        mesh.openmvs_dir(proj.config)  # fail here, before detaching
    except mesh.OpenMVSMissing as e:
        raise _fail(str(e)) from e
    if detach:
        logf = mesh.logfile_for(proj)
        cmd = [sys.executable, "-m", "turntable2mesh.cli", "mesh", str(proj.root),
               "--mode", p.mask_mode, "--log", str(logf), "--wait-ram"]  # fmt: skip
        cmd += ["--force"] if force else []
        cmd += ["--ram-margin", str(ram_margin)] if ram_margin is not None else []
        with open(logf, "a") as fh:
            child = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
        typer.echo(f"started mesh ({p.mask_mode}) in the background: PID {child.pid}")
        typer.echo(f"  log: {logf}")
        typer.echo(f"  follow: turntable2mesh status {proj.root}")
        return
    command = " ".join(sys.argv)
    try:
        res = mesh.run(proj, p, force=force, logfile=Path(log_file) if log_file else None,
                       command=command, wait_for_ram=wait_ram)  # fmt: skip
    except (NeedsInput, mesh.ResourceBusy, mesh.OpenMVSMissing, RuntimeError) as e:
        raise _fail(str(e)) from e
    for r in res:
        _report(r)
    s = mesh.summary_for(proj, p.mask_mode)
    if s:
        typer.echo(
            f"mesh: {proj.root / s['mesh']} ({s['vertices']:,} vertices, {s['faces']:,} faces)"
        )


@app.command("finish")
def finish_cmd(
    project: ProjectArg,
    mode: Annotated[
        str | None, typer.Option(help="Mask mode (default: [params.mesh] mask_mode)")
    ] = None,
    level: Annotated[
        int | None,
        typer.Option(help="TextureMesh image level (default: the finest the RAM model fits)"),
    ] = None,
    watertight: Annotated[
        bool,
        typer.Option(
            "--watertight",
            help="Close every hole of the working mesh with a smooth patch (off by default; "
            "[params.finish] watertight)",
        ),
    ] = False,
    ram_target: Annotated[
        float | None,
        typer.Option(
            "--ram-target",
            help="GiB the texture run is planned to stay under, with the on-demand OpenMVS build "
            "(default: half the RAM; [params.finish] ram_target_gib)",
        ),
    ] = None,
    frames: Annotated[
        Path | None,
        typer.Option(
            "--frames",
            help="Texture from only the frames listed in this file (one name per line; lines "
            "starting with # say how they were chosen and go into summary.json). Default: every "
            "frame ([params.finish] texture_frames)",
        ),
    ] = None,
    sharpness: Annotated[
        float | None,
        typer.Option(
            "--sharpness",
            help="TextureMesh's sharpening weight, 0 = no sharpening (default: TextureMesh's own, "
            "0.5; [params.finish] sharpness_weight, -1 = its own)",
        ),
    ] = None,
    force: Force = False,
) -> None:
    """Finished asset after the mesh stage (beside it; nothing of the mesh export changes): a
    working mesh, its own UV atlas, the OpenMVS texture baked onto it and a normal map from the
    full mesh -> 60_exports/finish/<mode>/ (asset.obj, colour.png, normal.png, uv_layout.png,
    summary.json). Needs the `finish` extra (Open3D, xatlas), OpenMVS and Blender."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import mesh

    proj = _open(project, "finish")
    p = _finish_params(proj, level, watertight, ram_target, frames, sharpness)
    try:
        _finish(proj, p, mode, force)
    except (NeedsInput, mesh.ResourceBusy, mesh.OpenMVSMissing, ImportError, RuntimeError) as e:
        raise _fail(str(e)) from e


def _finish_params(proj, level: int | None = None, watertight: bool = False,
                   ram_target: float | None = None, frames: Path | None = None,
                   sharpness: float | None = None):  # fmt: skip
    """The finish params `finish` uses: [params.finish] (and a run's resolved settings, which
    `run` applies to the project in memory) with the command's options on top."""
    from turntable2mesh.stages import finish

    over: dict = {"texture_level": level} if level is not None else {}
    if watertight:
        over["watertight"] = True
    if ram_target is not None:
        over["ram_target_gib"] = ram_target
    if frames is not None:
        over["texture_frames"] = str(frames.expanduser().resolve())
    if sharpness is not None:
        over["sharpness_weight"] = sharpness
    return finish.params_for(proj, **over)


def _finish(proj, p, mode: str | None, force: bool) -> None:
    """The finish stage and its summary lines, for `finish` and `run`'s finish target (the same
    call, so both make the same asset)."""
    import json

    from turntable2mesh.stages import finish, mesh

    for r in finish.run(proj, p, mode=mode, force=force):
        _report(r)
    m = mode or mesh.params_for(proj).mask_mode
    s = json.loads((finish.out_dir(proj, m) / "summary.json").read_text())
    for line in finish.summary_text(s):
        typer.echo(line)
    typer.echo(f"asset: {proj.root / s['files']['mesh']['file']}")


@app.command()
def scale(
    project: ProjectArg,
    mode: Annotated[
        str | None, typer.Option(help="Mask mode (default: [params.mesh] mask_mode)")
    ] = None,
    force: Force = False,
) -> None:
    """Real-world size for the textured mesh (docs/DESIGN.md §4.8): markers, else [turntable]
    diameter with the rim measured in the solve, else [object] dimensions; the next source is a
    check.
    Writes scale.json and textured_scaled.obj (mm) beside the mesh. No OpenMVS needed."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import mesh
    from turntable2mesh.stages import scale as S

    proj = _open(project, "scale")
    try:
        r = S.run(proj, mode, force=force)
    except (NeedsInput, ValueError) as e:
        raise _fail(str(e)) from e
    _report(r)
    s = r.summary
    if s["units"] == "mm":
        ext = " × ".join(f"{e:g}" for e in sorted(s["extents_mm"], reverse=True))
        typer.echo(f"scale: {s['scale_factor']:g} mm per solve unit from {s['scale_source']}; "
                   f"box {ext} mm")  # fmt: skip
        if s.get("check_source"):
            typer.echo(f"check: {s['check_source']} differs by {s['check_difference_pct']:+.2f} %")
        if "rim_diameter_mm" in s:
            typer.echo(f"turntable rim measured in the solve: {s['rim_diameter_mm']:g} mm")
    else:
        typer.echo("scale: no source (set [object] dimensions or [turntable] diameter)")
    mesh.write_summaries(proj, mesh.params_for(proj, **({"mask_mode": mode} if mode else {})))


@app.command("cull")
def cull_cmd(
    project: ProjectArg,
    apply: Annotated[
        bool,
        typer.Option(
            "--apply",
            help="Drop the proposed frames that pass the coverage check (moved to [[excluded]] "
            "in grouping.toml, logged to 50_reports/logs/cull-*.jsonl). Default: dry run",
        ),
    ] = False,
    workers: Annotated[int | None, typer.Option(help="Worker processes (default 4)")] = None,
    force: Force = False,
) -> None:
    """Blurred and broken photos: a ranked proposal with full-res crops
    (50_reports/cull/index.html). Dry run unless --apply."""
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import cull

    proj = _open(project, "cull")
    try:
        p = cull.params_for(proj, **({"workers": workers} if workers is not None else {}))
        r = cull.run(proj, p, force=force)
    except (NeedsInput, ValueError) as e:
        raise _fail(str(e)) from e
    _report(r)
    typer.echo(f"proposal: {proj.root / r.summary['html']}")
    if apply:
        dropped = cull.apply(proj)
        typer.echo(f"dropped {len(dropped)} frame(s): {', '.join(dropped) or '-'}")
    elif r.summary["proposed_drops"]:
        typer.echo("dry run: nothing dropped (re-run with --apply to drop them)")


@app.command("mask-changes")
def mask_changes_cmd(
    project: ProjectArg,
    against: Annotated[
        Path | None,
        typer.Option(
            help="Compare with this folder of masks instead of the last run's baseline: a "
            "project (or its 20_masks) or a folder of <stem>.png"
        ),
    ] = None,
    threshold: Annotated[int, typer.Option(help="Sheet frames changed by more than this")] = 500,
) -> None:
    """Rewrite the mask-changes report (50_reports/mask_changes/): pixels gained / lost per
    frame and a sheet of the frames over the threshold (cyan gained, red lost)."""
    from turntable2mesh.qa import mask_changes
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    proj = _open(project, "mask-changes")
    if against is not None and not against.expanduser().is_dir():
        raise _fail(f"no folder {against}")
    fi = mask.frame_index(proj)
    mc = mask_changes.report(
        proj,
        load_grouping(proj).rings,
        {s: proj.root / f.ml for s, f in fi.items()},
        threshold,
        against.expanduser().resolve() if against else None,
    )
    typer.echo(f"mask changes: {mask_changes.describe(mc)}")
    for page in mc.get("sheets", []):
        typer.echo(f"  sheet: {proj.root / page}")


@app.command("export")
def export_cmd(
    project: ProjectArg,
    force: Force = False,
    target: Annotated[
        str,
        typer.Option(
            help="Package: colmap (60_exports/colmap/), photocatch (60_exports/photocatch/) or "
            "realityscan (60_exports/realityscan/, unverified)"
        ),
    ] = "colmap",
    out: Annotated[
        Path | None,
        typer.Option(help="photocatch: also copy the package (60_exports/photocatch/) here"),
    ] = None,
    fmt: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="photocatch: png (default, lossless, exact black background) or jpeg (quality "
            "95; a faint halo of 1-20 levels just outside the mask)",
        ),
    ] = None,
    zip_: Annotated[
        bool,
        typer.Option(
            "--zip", help="photocatch, realityscan: also zip the package (or the --out copy)"
        ),  # fmt: skip
    ] = False,
    workers: Workers = None,
) -> None:
    """Write an export package: `colmap` to 60_exports/colmap/, or `photocatch` (masked
    full-resolution photos with a pure black background, for Apple Object Capture) to
    60_exports/photocatch/, with a copy in --out when given."""
    from turntable2mesh.colmap.tool import ColmapError
    from turntable2mesh.core.stage import NeedsInput

    if target == "photocatch":
        from turntable2mesh.exporters import photocatch

        if fmt not in (None, "jpeg", "png"):
            raise _fail(f"--format must be jpeg or png, not {fmt!r}")
        proj = _open(project, "export")
        from turntable2mesh.core import pipeline

        pipeline.set_target("export-photocatch")
        dest = out.expanduser().resolve() if out is not None else None
        if dest is not None and dest.is_relative_to(photocatch.export_dir(proj).resolve()):
            raise _fail("--out must be outside 60_exports/photocatch/ (it gets a copy of it)")
        try:
            p = photocatch.params_for(proj, **({"fmt": fmt} if fmt else {}))
            res = photocatch.run_project(proj, p, force=force, workers=workers)
        except (NeedsInput, ValueError) as e:
            raise _fail(str(e)) from e
        _report(res)
        folder = photocatch.export_dir(proj)
        typer.echo(f"  folder: {folder}")
        if dest is not None:
            folder = photocatch.copy_to(proj, dest)
            typer.echo(f"  copy: {folder}")
        if zip_:
            typer.echo(f"  zip: {photocatch.zip_folder(folder)}")
        return
    if target == "realityscan":
        from turntable2mesh.core import pipeline
        from turntable2mesh.exporters import realityscan

        if out is not None or fmt is not None:
            raise _fail("--out and --format are for photocatch")
        proj = _open(project, "export")
        pipeline.set_target("export-realityscan")
        try:
            res = realityscan.run_project(proj, force=force, workers=workers)
        except (NeedsInput, ValueError) as e:
            raise _fail(str(e)) from e
        _report(res)
        folder = realityscan.export_dir(proj)
        typer.echo(f"  folder: {folder} (unverified: built to Epic's docs, see README.txt)")
        if zip_:
            typer.echo(f"  zip: {realityscan.zip_folder(folder)}")
        return
    if target != "colmap":
        raise _fail(f"unknown --target {target!r} (colmap, photocatch, realityscan)")
    from turntable2mesh.exporters import colmap as colmap_export

    proj = _open(project, "export")
    try:
        _report(colmap_export.run(proj, force=force))
    except (NeedsInput, ColmapError) as e:
        raise _solve_error(e) from e


@app.command("run")
def run_cmd(
    project: ProjectArg,
    gpu: GpuOpt = None,
    force: Annotated[bool, typer.Option(help="Re-run every stage, ignoring caches")] = False,
    turntable_diameter: DiameterOpt = None,
    targets_opt: Annotated[
        str | None,
        typer.Option(
            "--targets",
            help="Outputs to make, comma-separated: colmap, mesh, splat, photocatch, "
            "realityscan, finish (the mesh is made first) (default: the preset's, else colmap)",
        ),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(help="Targets and settings from ~/.config/turntable2mesh/presets/NAME.toml"),
    ] = None,
    sets: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="A target setting, over the preset and project.toml: target.key=value "
            "(e.g. photocatch.fmt=jpeg); repeatable",
        ),
    ] = None,
    overlap: Annotated[
        bool,
        typer.Option(
            help="With both mesh and splat: train the splat (GPU) while the mesh stages (CPU) "
            "run, under one RAM guard (--no-overlap: one after the other)"
        ),
    ] = True,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Check only: mask, solve, validate, audit, autofix and the flag list, then stop "
            "(no COLMAP export, no targets); says how many frames need a human",
        ),
    ] = False,
) -> None:
    """mask -> solve -> validate -> audit -> autofix -> the targets (default: colmap export),
    headless. Settings: repo defaults < preset < project.toml < --set. Exit 3 if the grouping
    isn't confirmed or a ring has no prompts, 2 if a gate fails (the COLMAP export is still
    written; the other targets are skipped). With both mesh and splat, the splat trains beside
    the mesh (core/memguard.py) unless --no-overlap. --check: the same chain without the COLMAP
    export, then the flag list, and stop (same exit codes); a later run finds it up to date."""
    import time

    from turntable2mesh.colmap.tool import ColmapError
    from turntable2mesh.core import events as ev
    from turntable2mesh.core import prompts as P
    from turntable2mesh.core import targets as T
    from turntable2mesh.core.stage import NeedsInput, default_code_changes
    from turntable2mesh.exporters import colmap as colmap_export
    from turntable2mesh.gpu.runner import GpuTaskError
    from turntable2mesh.ml.registry import WeightsError
    from turntable2mesh.qa import mask_changes
    from turntable2mesh.stages import audit, autofix, mask, solve, validate
    from turntable2mesh.stages.group import load_grouping

    default_code_changes("skip")  # Process: code-only staleness with no output effect waits
    chosen = targets_opt is not None or preset is not None or bool(sets)
    if check and chosen:
        raise _fail("--check makes no outputs: leave out --targets, --preset and --set")
    proj = _open(project, "run")
    _diameter(proj, turntable_diameter)
    if check:  # no targets: the chain without the COLMAP export, then the flag list
        res_t = T.Resolved([], "check", None, None, {})
    else:
        try:
            res_t = T.resolve(proj.project_params(),
                              T.parse_targets(targets_opt) if targets_opt is not None else None,
                              T.load_preset(preset) if preset else None,
                              T.parse_sets(sets or []))  # fmt: skip
        except T.TargetError as e:
            raise _fail(str(e)) from e
        if "finish" in res_t.targets:  # said now, not after hours of masks, solve and mesh
            from turntable2mesh import finish as F

            if gone := F.missing_libs():
                raise _fail(f"finished asset: {', '.join(gone)} not installed: {F.EXTRA_HINT}, "
                            "or leave the finished asset out of this run")  # fmt: skip
        T.apply(proj, res_t)
        T.record_run(proj, res_t)
    ev.emit("targets", **res_t.record())
    if chosen:  # without the new options the console output is as before
        for line in res_t.describe():
            typer.echo(line)
    times: dict[str, float] = {}
    try:
        from turntable2mesh.core.pipeline import blocked_text

        g = load_grouping(proj)
        if not g.confirmed or P.missing(proj, [r.id for r in g.rings]):
            # the steps before mask that run doesn't do itself
            text = blocked_text(proj, "mask", action="run", include_target=False)
            raise NeedsInput(text or "grouping not confirmed or anchors missing")
        gpu_n = _gpu(proj, gpu)
        mask_changes.snapshot(proj, g.rings)  # what this run changes (the mask-changes report)
        t = time.monotonic()
        masks = mask.run(proj, gpu_n, force=force)
        times["mask"] = time.monotonic() - t
        for res in masks:
            s = res.summary
            typer.echo(f"mask {res.unit:<10} (a) {s.get('flag_a')}  (b) {s.get('flag_b')}")
        for stage, fn in (
            ("solve", solve.run),
            ("validate", validate.run),
            ("audit", audit.run),
            ("autofix", lambda p, force: autofix.run(p, gpu_n, force=force)),
            *([("export", colmap_export.run)] if "colmap" in res_t.targets else []),
        ):
            t = time.monotonic()
            res = fn(proj, force=force)
            if stage == "solve" and mask.base_fit_pending(proj):
                # a new project's first solve: fit the round base on it, mask and solve once
                # more (stages/base_fit.py; skipped sets change nothing)
                typer.echo("round base: checking the first solve for a round base")
                mask.run(proj, gpu_n)
                res = solve.run(proj)
            times[stage] = time.monotonic() - t
            _report(res)
    except NeedsInput as e:
        raise _fail(str(e), EXIT_NEEDS_INPUT) from e
    except (GpuTaskError, WeightsError, ColmapError) as e:
        raise _fail(str(e)) from e
    fi = mask.frame_index(proj)
    mc = mask_changes.report(proj, g.rings, {s: proj.root / f.ml for s, f in fi.items()})
    typer.echo(f"mask changes: {mask_changes.describe(mc)}")
    for page in mc.get("sheets", []):
        typer.echo(f"  sheet: {proj.root / page}")
    from turntable2mesh.core.durations import fmt_duration

    gate = validate.run(proj).summary.get("gate", {})
    if check:  # the flag list and stop; a later run finds these stages up to date
        _check_flags(proj, gate, force, times)
        return
    _run_targets(proj, res_t, bool(gate.get("pass")), force, times, overlap=overlap)
    typer.echo("wall clock: " + ", ".join(f"{k} {fmt_duration(v)}" for k, v in times.items()))
    if not gate.get("pass"):
        raise _fail(f"gate FAILED: {gate} (see 50_reports/gate.json)", EXIT_GATE)
    typer.secho("gate passed", fg=typer.colors.GREEN)


def needs_human(data: dict | None) -> int:
    """Frames the flag list (flags.json) marks as needing a human: class A or B (C is noted)."""
    return sum(1 for fr in (data or {}).get("frames", []) if fr.get("A") or fr.get("B"))


def _check_flags(proj, gate: dict, force: bool, times: dict[str, float]) -> None:
    """`run --check` after the shared chain: the flag list (written on a failed gate too when
    the stage can), the wall clock, the gate, and last the count of frames needing a human.
    Exit 2 when the gate failed, 3 when an input is missing."""
    import time

    from turntable2mesh.core.durations import fmt_duration
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import flags

    ok = bool(gate.get("pass"))
    t0 = time.monotonic()
    made = False
    try:
        _report(flags.run(proj, force=force))
        made = True
    except NeedsInput as e:
        raise _fail(str(e), EXIT_NEEDS_INPUT) from e
    except RuntimeError as e:
        if ok:
            raise _fail(str(e)) from e
    times["flags"] = time.monotonic() - t0
    typer.echo("wall clock: " + ", ".join(f"{k} {fmt_duration(v)}" for k, v in times.items()))
    if ok:
        typer.secho("gate passed", fg=typer.colors.GREEN)
    if made:
        n = needs_human(flags.load(proj))
        typer.echo(f"check done: {n} frame{'' if n == 1 else 's'} flagged as needing a human "
                   f"(see {flags.report_dir(proj) / 'index.html'})")  # fmt: skip
    else:
        typer.echo("check done: no flag list (the gate failed before the stage could make one)")
    if not ok:
        raise _fail(f"gate FAILED: {gate} (see 50_reports/gate.json)", EXIT_GATE)


def _start_splat_branch(proj, force: bool):
    """The splat targets as a child process (`splat-branch`), so they train while this process
    runs the mesh. Its PID leaves this process's resource samples (core/resources.EXCLUDE), so
    each mesh stage's peak is its own; it reports to the same events file and log."""
    import json
    import subprocess
    import sys

    from turntable2mesh.core import resources

    cmd = [sys.executable, "-m", "turntable2mesh.cli", "splat-branch", str(proj.root),
           "--overlay", json.dumps(getattr(proj, "run_overlay", None) or {}), "--gpu", "0",
           *(["--force"] if force else [])]  # fmt: skip
    child = subprocess.Popen(cmd)  # inherits stdout/stderr, the events file and --code-changes
    resources.EXCLUDE.add(child.pid)
    typer.echo(f"splat: training beside the mesh (PID {child.pid})")
    return child


def _run_targets(proj, res, gate_pass: bool, force: bool, times: dict[str, float],
                 overlap: bool = True) -> None:  # fmt: skip
    """The targets after the shared chain, other than the COLMAP export (written in the chain):
    the fullres export first when a target needs it, then the flag list (before the packages:
    their READMEs list its frames), then each in the list's order. With both mesh and splat (and
    `overlap`), the splat targets run in a child process beside the others (core/memguard.py
    guards RAM across both); the run ends when both have ended."""
    import sys
    import time

    from turntable2mesh.core import targets as T
    from turntable2mesh.core.stage import NeedsInput

    extra = [t for t in res.targets if t != "colmap"]
    if not extra:
        return
    if not gate_pass:
        typer.echo(f"targets skipped (the gate failed): {', '.join(extra)}")
        return
    from turntable2mesh.exporters import fullres, photocatch, realityscan
    from turntable2mesh.stages import mesh, splat

    side = overlap and "mesh" in extra and "splat" in extra
    child, err = None, None
    try:
        if any("fullres" in T.TARGETS[t].needs for t in extra):
            t0 = time.monotonic()
            _report(fullres.run(proj, force=force))
            times["fullres"] = time.monotonic() - t0
        t_side = time.monotonic()
        if side:
            child = _start_splat_branch(proj, force)
        # the flag list before the targets: the packages' READMEs list the frames to look at, and
        # its zooms read the fullres export when there is one (the splat branch needn't wait)
        from turntable2mesh.stages import flags

        t0 = time.monotonic()
        _report(flags.run(proj, force=force))
        times["flags"] = time.monotonic() - t0
        for t in extra:
            if side and t == "splat":
                continue
            t0 = time.monotonic()
            if t == "mesh":
                for r in mesh.run(proj, mesh.params_for(proj), force=force,
                                  command=" ".join(sys.argv)):  # fmt: skip
                    _report(r)
            elif t == "splat":
                v = splat.default_variant(proj)
                for variant in splat.VARIANTS if v == "both" else (v,):
                    _report(splat.run(proj, variant, 0, force=force))  # Brush on GPU 0
            elif t == "photocatch":
                _report(photocatch.run_project(proj, force=force))
            elif t == "realityscan":
                _report(realityscan.run_project(proj, force=force))
            elif t == "finish":  # after the mesh (resolve puts it first), as `finish` with no
                _finish(proj, _finish_params(proj), None, force)  # options: --set finish.…
            times[t] = time.monotonic() - t0
    except (NeedsInput, mesh.ResourceBusy, mesh.OpenMVSMissing, RuntimeError, ValueError,
            ImportError) as e:  # fmt: skip
        err = e
    finally:
        if child is not None:  # the run ends when both branches have ended
            if child.poll() is None:
                typer.echo(f"waiting for the splat branch (PID {child.pid})")
            code = child.wait()
            times["side by side (splat with the others)"] = time.monotonic() - t_side
            if code != 0 and err is None:
                err = RuntimeError(f"splat branch failed (exit {code}); see the log above")
    if err is not None:
        raise _fail(str(err)) from err


@app.command("splat-branch", hidden=True)
def splat_branch_cmd(
    project: ProjectArg,
    overlay: Annotated[str, typer.Option(help="The run's resolved settings (JSON)")] = "{}",
    gpu: Annotated[int, typer.Option(help="GPU index for Brush (Vulkan)")] = 0,
    force: Force = False,
) -> None:
    """`run`'s splat targets in their own process, beside the mesh (started by `run`)."""
    import json

    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import splat

    proj = _open(project, "splat")
    proj.run_overlay = json.loads(overlay)  # the preset and --set values, as in `run`
    try:
        v = splat.default_variant(proj)
        for variant in splat.VARIANTS if v == "both" else (v,):
            _report(splat.run(proj, variant, gpu, force=force))
    except (NeedsInput, RuntimeError, ValueError) as e:
        raise _fail(str(e)) from e


@app.command("presets")
def presets_cmd() -> None:
    """List the presets in ~/.config/turntable2mesh/presets/ (targets and settings for `run
    --preset NAME`), and the targets."""
    from turntable2mesh.core import targets as T

    typer.echo(f"presets in {T.presets_dir()}:")
    names = T.list_presets()
    for n in names:
        try:
            p = T.load_preset(n)
            typer.echo(f"  {n}: {', '.join(p.targets) or '(no targets)'}"
                       + (f"  {p.description}" if p.description else ""))  # fmt: skip
        except T.TargetError as e:
            typer.echo(f"  {n}: unreadable ({e})")
    if not names:
        typer.echo("  none (an example: examples/presets/colmap-and-mesh.toml in the repo)")
    typer.echo("targets:")
    for t in T.TARGETS.values():
        state = "" if t.built else " (not built yet, unverified)"
        typer.echo(f"  {t.name}: {t.title}{state}")


@app.command("models")
def models_cmd(
    action: Annotated[str, typer.Argument(help="'fetch' downloads and verifies all weights")],
) -> None:
    """Download model weights (pinned hashes) into the model cache."""
    from turntable2mesh.core.config import load_config
    from turntable2mesh.ml import registry

    if action != "fetch":
        raise _fail(f"unknown action '{action}' (only 'fetch')")
    cfg = load_config()
    for name in registry.MODELS:
        try:
            typer.echo(f"{name}: {registry.fetch(cfg, name)}")
        except registry.WeightsError as e:
            raise _fail(str(e)) from e


@app.command()
def status(
    project: ProjectArg,
    json_out: Annotated[
        bool, typer.Option("--json", help="One JSON object, for scripts and the desktop app")
    ] = False,
) -> None:
    """Show each stage as done / stale / missing."""
    if json_out:
        import json

        from turntable2mesh.core.status import project_status

        try:
            st = project_status(project)
        except Exception as e:  # noqa: BLE001 - not a project, unreadable project.toml
            raise _fail(str(e)) from e
        typer.echo(json.dumps(st, indent=1, default=str))
        return
    from turntable2mesh.core.sources import SourceChanged
    from turntable2mesh.core.stage import freshness, load_manifest
    from turntable2mesh.core.status import unit_states
    from turntable2mesh.stages import ingest

    proj = _open(project, "status")
    states = unit_states(proj)  # a stale stage makes everything downstream of it stale
    rows = []
    try:
        spec = ingest.cache_spec(proj, ingest.params_for(proj))
        state = freshness(proj, spec)
    except SourceChanged:  # no sources.json yet
        state = "missing"
    m = load_manifest(proj, "ingest")
    rows.append(("ingest", state, m.finished if m else ""))
    from turntable2mesh.core.stage import NeedsInput
    from turntable2mesh.stages import group

    try:
        gstate = freshness(proj, group.cache_spec(proj, group.params_for(proj)))
    except NeedsInput:
        gstate = "missing"
    gm = load_manifest(proj, "group")
    gus = states.get(("group", None))
    gwhen = gm.finished if gm else ""
    if gus is not None and gus.state == "stale":
        gstate = "stale"
    elif gus is not None and gus.note:  # confirmed grouping, only the grouping rules changed
        gstate, gwhen = "done", f"{gwhen} ({gus.note})"
    rows.append(("group", gstate, gwhen))
    try:
        g = group.load_grouping(proj)
        conf = "confirmed" if g.confirmed else "NOT confirmed"
        rows.append(("grouping", conf, f"{len(g.rings)} rings, {len(g.excluded)} excluded"))
    except NeedsInput:
        rows.append(("grouping", "missing", ""))
    except group.GroupError as e:
        rows.append(("grouping", "INVALID", str(e)))
    for name, state, when in rows:
        typer.echo(f"{name:<10} {state:<8} {when}")
    _mesh_status(proj, states)


def _mesh_status(proj, states: dict) -> None:
    """Mesh jobs: running / died / failed from the running records, else finished (manifest)."""
    from turntable2mesh.core.running import running_records
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import mesh

    recs = {(r["stage"], r["unit"]): r for r in running_records(proj)
            if r["stage"] in mesh.STAGES}  # fmt: skip
    modes = sorted({u for _, u in recs} | {d.name for d in mesh.root_dir(proj).glob("*")
                                           if d.is_dir()})  # fmt: skip
    for mode in modes:
        for stage in mesh.STAGES:
            r = recs.get((stage, mode))
            m = load_manifest(proj, stage, mode)
            if r:
                st = r["state"]
                extra = f"PID {r['pid']}, started {r['started']}, log {r['log']}"
                if st == "failed":
                    extra += f" ({r.get('error', '')[:120]})"
            elif (
                m
                and states.get((stage, mode))
                and states[(stage, mode)].state in ("stale", "older code")
            ):
                us = states[(stage, mode)]
                st, extra = us.state, f"{m.finished} ({us.reason})"
            elif m:
                st, extra = "finished", m.finished
            else:
                continue
            typer.echo(f"{stage + '[' + mode + ']':<26} {st:<8} {extra}")


@app.command("set")
def set_cmd(
    project: ProjectArg,
    name: Annotated[
        str | None, typer.Argument(help="Setting, e.g. turntable.diameter (omit to list them)")
    ] = None,
    values: Annotated[
        list[str] | None,
        typer.Argument(help="Value(s); for object.dimensions the first is the longest side"),
    ] = None,
    unset: Annotated[bool, typer.Option("--unset", help="Remove the setting")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print the result as JSON")] = False,
) -> None:
    """Change a project.toml setting with validation, keeping the file's comments. Camera
    overrides keep the EXIF originals in [camera.exif]; a focal length override makes the solve
    stale (model and lens are labels)."""
    import json

    from turntable2mesh.core import settings as S

    proj = _open(project, "set")
    if name is None:
        cur = S.current(proj)
        if json_out:
            typer.echo(json.dumps(cur, indent=1, default=str))
            return
        for k, s in S.SETTINGS.items():
            typer.echo(f"{k:<20} {cur.get(k)!r:<24} {s.help}")
        if "camera.exif" in cur:
            typer.echo(f"{'camera.exif':<20} {cur['camera.exif']!r}")
        for k, v in cur.items():
            if k.startswith("params."):
                typer.echo(f"{k:<20} {v!r:<24} stage setting (this project)")
        typer.echo("params.<section>.<key>  stage settings, e.g. params.mesh.refine false (the "
                   "same names as run --set)")  # fmt: skip
        return
    if unset and values:
        raise _fail("--unset takes no values")
    if not unset and not values:
        raise _fail(f"{name}: give a value (or --unset)")
    try:
        written = S.apply(proj, name, None if unset else list(values or []))
    except KeyError as e:
        raise _fail(str(e.args[0])) from e
    except FileNotFoundError as e:
        raise _fail("camera overrides need frames.json: run ingest first") from e
    except ValueError as e:
        raise _fail(str(e)) from e
    if json_out:
        typer.echo(json.dumps(written, indent=1, default=str))
    else:
        for k, v in written.items():
            typer.echo(f"{k} = {v!r}" if v is not None else f"{k} removed")
        from turntable2mesh.stages.solve import SOLVE_CAMERA_KEYS

        if name.startswith("camera.") and name.split(".", 1)[1] in SOLVE_CAMERA_KEYS:
            typer.echo("note: the solve and every stage after it are now stale")


scale_check_app = typer.Typer(
    help="Your own ruler measurements of the object ([[scale.check]] in project.toml): add, "
    "list, remove. Stored only for now; a check never changes the scale."
)
app.add_typer(scale_check_app, name="scale-check")


@scale_check_app.command("add")
def scale_check_add(
    project: ProjectArg,
    name: Annotated[str, typer.Argument(help='What was measured, e.g. "base top diameter"')],
    length: Annotated[str, typer.Argument(help='Length with a unit, e.g. "9.7 cm"')],
    kind: Annotated[
        str, typer.Option(help="diameter | height (along the turntable axis) | length")
    ] = "length",
    part: Annotated[str | None, typer.Option(help="Part of the object, e.g. base, spear")] = None,
    reliable: Annotated[
        bool, typer.Option("--reliable", help="The measurement you trust most")
    ] = False,
) -> None:
    """Add one measurement, keeping project.toml's comments."""
    from turntable2mesh.core import scale_checks as SC
    from turntable2mesh.core.project import Project

    proj = _open(project, "scale-check")
    check = SC.ScaleCheck(name=name.strip(), length=length.strip(), kind=kind, part=part,
                          reliable=reliable)  # fmt: skip
    try:
        text = SC.add_check(proj.project_toml.read_text(), check)
    except ValueError as e:
        raise _fail(str(e)) from e
    proj.project_toml.write_text(text)
    proj.meta = Project.open(proj.root).meta
    typer.echo(f"added: {_check_line(check)}")


@scale_check_app.command("list")
def scale_check_list(
    project: ProjectArg,
    json_out: Annotated[bool, typer.Option("--json", help="Print as JSON")] = False,
) -> None:
    """List the measurements in file order."""
    import json

    from turntable2mesh.core import scale_checks as SC

    proj = _open(project, "scale-check", log=False)
    try:
        checks = SC.load_checks(proj.meta)
    except ValueError as e:
        raise _fail(str(e)) from e
    if json_out:
        typer.echo(json.dumps([c.as_dict() | {"mm": c.mm} for c in checks], indent=1))
        return
    if not checks:
        typer.echo("no scale checks (add one: turntable2mesh scale-check add PROJECT NAME LENGTH)")
    for c in checks:
        typer.echo(_check_line(c))


@scale_check_app.command("remove")
def scale_check_remove(
    project: ProjectArg, name: Annotated[str, typer.Argument(help="The check's name")]
) -> None:
    """Remove one measurement by name."""
    from turntable2mesh.core import scale_checks as SC
    from turntable2mesh.core.project import Project

    proj = _open(project, "scale-check")
    try:
        text = SC.remove_check(proj.project_toml.read_text(), name)
    except KeyError as e:
        raise _fail(str(e.args[0])) from e
    except ValueError as e:
        raise _fail(str(e)) from e
    proj.project_toml.write_text(text)
    proj.meta = Project.open(proj.root).meta
    typer.echo(f"removed: {name}")


def _check_line(c) -> str:
    extra = ", ".join(x for x in (c.part and f"part {c.part}", c.reliable and "reliable") if x)
    return f"{c.name:<28} {c.length:>9} ({c.mm:g} mm)  {c.kind}" + (f"  [{extra}]" if extra else "")


@app.command("app")
def app_cmd(
    project: Annotated[
        Path | None, typer.Argument(help="Project folder to open (optional)")
    ] = None,
    screenshot: Annotated[
        Path | None,
        typer.Option(help="Save a PNG of every screen into this folder and exit (works offscreen)"),
    ] = None,
    default_theme: Annotated[
        bool, typer.Option(help="Use the repo's neutral theme, ignoring the user theme")
    ] = False,
) -> None:
    """Open the desktop window (needs the optional `app` group: uv sync --group app).
    Logs to ~/.local/state/turntable2mesh/app.log; a failure while starting shows a dialog."""
    try:
        import PySide6  # noqa: F401
    except ImportError as e:
        import sys

        from turntable2mesh.core import desktop

        msg = "the app needs PySide6: uv sync --group app"
        lp = desktop.start_app_log()
        logging.getLogger("turntable2mesh").error("the app didn't start: %s (%s)", msg, e)
        if not sys.stderr.isatty():  # started from the menu: nobody reads stderr
            desktop.notify_without_qt("turntable2mesh didn't start",
                                      msg + (f"\nThe log: {lp}" if lp else ""))  # fmt: skip
        raise _fail(msg) from e
    from turntable2mesh.app.main import run

    raise typer.Exit(run(project, screenshot, default_theme))


@app.command("install-desktop")
def install_desktop_cmd() -> None:
    """Add turntable2mesh to the desktop's application menu: a .desktop entry and an icon under
    ~/.local/share, starting this install's `app` (the binary this command runs from). An entry
    already there under the same name is replaced; a copy of it is kept in
    ~/.local/state/turntable2mesh/."""
    from turntable2mesh.core import desktop

    r = desktop.install()
    typer.echo(f"menu entry: {r.entry}")
    typer.echo(f"  Exec={r.exec_}")
    typer.echo(f"icon: {r.icon}" + (f" and {r.png}" if r.png else ""))
    if r.replaced == "hand-written":
        typer.echo(f"replaced the entry that was there (not made by install-desktop); its text: "
                   f"{r.kept_copy}")  # fmt: skip
    elif r.replaced == "ours":
        typer.echo("replaced the earlier install-desktop entry")
    typer.echo(f"app log: {desktop.app_log_path()}")
    for n in r.notes:
        typer.secho(f"note: {n}", fg=typer.colors.YELLOW)


@app.command("uninstall-desktop")
def uninstall_desktop_cmd(
    force: Annotated[
        bool, typer.Option(help="Also remove an entry install-desktop didn't write")
    ] = False,
) -> None:
    """Remove the menu entry and icon install-desktop wrote. The app log and the recent-projects
    list in ~/.local/state/turntable2mesh/ stay."""
    from turntable2mesh.core import desktop

    r = desktop.uninstall(force=force)
    for p in r.removed:
        typer.echo(f"removed {p}")
    if not r.removed and not r.notes:
        typer.echo("nothing to remove: no menu entry or icon from install-desktop")
    for n in r.notes:
        typer.secho(f"note: {n}", fg=typer.colors.YELLOW)


def entry() -> None:
    """The installed commands and `python -m turntable2mesh.cli`: the app, plus a final `exit`
    event with the exit code when events are on (--events)."""
    from turntable2mesh.core import events

    try:
        app()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        events.emit("exit", exit_code=code)
        raise
    except BaseException:
        events.emit("exit", exit_code=1)
        raise


if __name__ == "__main__":
    entry()
