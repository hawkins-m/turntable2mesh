"""`python -m turntable2mesh.app.doctor_probe`: `turntable2mesh doctor`'s checks as one JSON line
(prefixed DOCTOR) for the app's Check setup dialog (app/setupcheck.py). Run as a child process:
the checks start programs and GPU probes, which never run inside the window
(project rule: GPU work runs in a subprocess)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

PREFIX = "DOCTOR"


def main() -> int:
    from turntable2mesh.doctor import run_all

    try:
        checks = [asdict(c) for c in run_all()]
    except Exception as e:  # noqa: BLE001 - reported to the dialog, not a traceback
        print(PREFIX + json.dumps({"error": f"{type(e).__name__}: {e}"}), flush=True)
        return 1
    print(PREFIX + json.dumps({"checks": checks}), flush=True)
    return 0


def parse(output: str) -> dict:
    """The probe's result from its output: {"checks": [...]} or {"error": "..."}."""
    for line in reversed(output.splitlines()):
        if line.startswith(PREFIX):
            try:
                return json.loads(line[len(PREFIX) :])
            except ValueError:
                break
    return {"error": "the setup check gave no result" + (f": {output.strip()[-300:]}"
                                                           if output.strip() else "")}  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
