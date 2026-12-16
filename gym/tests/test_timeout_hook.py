"""Proof that the conftest per-test time limit fires (owner 12-16)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

CONFTEST = Path(__file__).with_name("conftest.py")


def test_unmarked_hanging_test_fails_loudly(tmp_path: Path) -> None:
    """An unmarked inner test that outlives the default limit must be killed.

    The inner run uses a copy of the real conftest with the default cut to 2 s,
    in a subprocess (the thread method ends the process on a hang). Without the
    conftest hook the inner test would sleep, pass and return 0.
    """
    src = CONFTEST.read_text()
    patched, n = re.subn(
        r"^GYM_TEST_TIMEOUT_S = \d+$", "GYM_TEST_TIMEOUT_S = 2", src, flags=re.M
    )
    assert n == 1
    (tmp_path / "conftest.py").write_text(patched)
    (tmp_path / "test_inner.py").write_text(
        "import time\n\n\ndef test_hangs():\n    time.sleep(8)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(tmp_path), "-p", "no:cacheprovider", "-q"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert "Timeout" in out, out
