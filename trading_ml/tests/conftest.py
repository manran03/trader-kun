import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_root(tmp_path):
    """Every test runs against its own empty folder, never the real data."""
    saved = dict(vars(settings))
    settings.use_root(tmp_path)
    yield tmp_path
    vars(settings).clear()
    vars(settings).update(saved)
