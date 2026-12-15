import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="cctv_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["DATA_DIR"] = f"{_tmp}/data"
os.environ["VIDEO_ROOTS"] = f"{_tmp}/videos"
os.environ["ADMIN_PASSWORD"] = "testpass"
os.environ["SECRET_KEY"] = "test-secret"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
Path(f"{_tmp}/videos").mkdir(parents=True, exist_ok=True)

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root():
    return Path(_tmp)
