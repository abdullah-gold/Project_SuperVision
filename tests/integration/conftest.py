"""Pytest fixtures for Phase 9 API integration tests."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest

from tests.integration.helpers import Harness, build_harness


@pytest.fixture
def harness_factory(tmp_path: Path):
    created: list[Harness] = []
    counter = {"n": 0}

    def _make(**kwargs: Any) -> Harness:
        counter["n"] += 1
        harness = build_harness(tmp_path / f"h{counter['n']}", **kwargs)
        created.append(harness)
        return harness

    yield _make
    for harness in reversed(created):
        with contextlib.suppress(Exception):
            harness.close()
