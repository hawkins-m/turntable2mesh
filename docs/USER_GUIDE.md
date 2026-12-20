# turntable2mesh user guide

How to use the desktop app, from a photo folder to the outputs. Installation is in
[INSTALL.md](INSTALL.md); this guide starts once `turntable2mesh doctor` passes.

## Starting the app

**From the menu.** Run this once, from the install you use:

```bash
uv run turntable2mesh install-desktop
```

turntable2mesh then appears in the desktop's application menu (under Graphics), with its icon. Pin it to
the dock like any other app. To take it out of the menu again: `uv run turntable2mesh uninstall-desktop`.

**From a terminal**, in the checkout: `uv run turntable2mesh app`, or `uv run turntable2mesh app <project folder>` to open a project
straight away.

**The start screen** (Import) has two buttons, *Photo folder…* for a new project and *Open
project…*, and under them the projects you opened recently, newest first. One click opens
one. A project whose folder has been moved or deleted drops off the list.

**When something goes wrong.** Started from the menu there is no terminal, so:

- if the app fails while starting, a dialog says why and where the log is;
- an error later on shows a dialog too; the window stays open and your work isn't lost;
- everything the app logs goes to `~/.local/state/turntable2mesh/app.log` (the last few logs are kept as
  `app.log.1`, `app.log.2`, …). Attach it when you report a problem.

Jobs (masks, solve, exports) keep their own logs in the project's `50_reports/logs/app/`, and keep running
when the window closes.

## Next

[WALKTHROUGH.md](WALKTHROUGH.md) follows one photo set from this screen to a finished asset, screen by
screen. [KNOWN_ISSUES.md](KNOWN_ISSUES.md) lists what can go wrong and what to do.
