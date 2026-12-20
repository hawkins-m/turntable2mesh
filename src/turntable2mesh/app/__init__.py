"""The desktop window (docs/DESIGN.md §6). PySide6 comes from the optional `app`
dependency group (`uv sync --group app`); nothing outside this package imports Qt for it.

    overview.py  read-only project summary from the files the CLI writes (no Qt)
    theme.py     tokens (core/theme.py) -> Qt palette and style sheet
    window.py    main window: step list, screens, overview, log pane
    main.py      QApplication entry, offscreen screenshots
    canvas.py    the edit canvas: image pyramid, zoom at the cursor, pan, overlay
    fixpage.py   the Fix page: canvas, tool rail, filmstrip, the editing sessions
"""
