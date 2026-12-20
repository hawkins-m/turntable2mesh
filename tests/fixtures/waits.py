"""How long window tests wait for a child process (a fake job, the setup check).

A ceiling, not a delay: `qtbot.waitUntil` returns as soon as its condition holds, so a quiet
machine runs these tests as fast as before. It is long because a machine busy with other work
(load average near 47 on 2026-12-11) can take tens of seconds just to start a Python child."""

JOB_MS = 120_000
