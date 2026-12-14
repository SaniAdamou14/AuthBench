"""No test depends on the free space of the machine running it.

`ingest.download.require_free_space` guards downloads and conversions with headroom; tests of the
guard patch `shutil.disk_usage` again, which overrides this default.
"""

from __future__ import annotations

import types

import pytest


@pytest.fixture(autouse=True)
def _ample_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "authbench.ingest.download.shutil.disk_usage",
        lambda _: types.SimpleNamespace(total=2**50, used=0, free=2**45),
    )
