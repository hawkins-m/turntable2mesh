"""COLMAP 4.x wrapper: the binary, command lines, model and database readers (DESIGN.md §4.6).

Command lines are built by pure functions (`commands`) so tests can check every option
against saved `colmap <command> -h` output without the binary.
"""
