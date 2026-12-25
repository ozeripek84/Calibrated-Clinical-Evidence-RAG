"""Nothing that was downloaded, or built from it, may be tracked by git."""

import subprocess
from pathlib import Path


def test_no_data_is_tracked():
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.run(
        ["git", "ls-files", "data", "models", "runs"], cwd=root, capture_output=True, text=True
    )
    assert tracked.returncode == 0 and tracked.stdout == ""
