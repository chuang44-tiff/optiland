"""Per-test time limit so a hung gym test fails loudly (owner 12-16).

Every gym test gets ``GYM_TEST_TIMEOUT_S`` unless it carries its own timeout
mark. The method is always ``thread``: the default ``signal`` method uses
SIGALRM / ITIMER_REAL, the same timer ``optivibe_gym.scoring.time_limit``
arms and then zeroes, so the first ``time_limit`` a test entered would
silently cancel the pytest limit. The thread method leaves SIGALRM to the gym,
dumps every thread's stack and kills the run on a hang.
"""

from __future__ import annotations

import pytest

GYM_TEST_TIMEOUT_S = 300
GYM_TIMEOUT_METHOD = "thread"


def pytest_configure(config: pytest.Config) -> None:
    """Fail the session if pytest-timeout is not installed."""
    if not config.pluginmanager.hasplugin("timeout"):
        raise pytest.UsageError(
            "gym tests need pytest-timeout (a per-test time limit is required "
            "so a hung test fails loudly): pip install pytest-timeout"
        )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Add the default thread-method timeout; reject non-thread timeout marks."""
    for item in items:
        mark = item.get_closest_marker("timeout")
        if mark is None:
            item.add_marker(
                pytest.mark.timeout(GYM_TEST_TIMEOUT_S, method=GYM_TIMEOUT_METHOD)
            )
        elif mark.kwargs.get("method") != GYM_TIMEOUT_METHOD:
            raise pytest.UsageError(
                f"{item.nodeid}: timeout mark must use method='thread' "
                "(signal would clash with scoring.time_limit)"
            )
