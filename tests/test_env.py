import os
import subprocess
from pathlib import Path

import pytest

from reopt_surrogate.env import load_env

REPO = Path(__file__).resolve().parents[1]


def test_env_file(tmp_path, monkeypatch):
    for k in ("RS_NEW", "RS_BLANK"):
        monkeypatch.setenv(k, "")  # so monkeypatch cleans up afterwards
        del os.environ[k]
    monkeypatch.setenv("RS_SET", "from-shell")
    (tmp_path / ".env").write_text('# note\nRS_NEW="a b"\nRS_BLANK=\nRS_SET=from-file\n')
    load_env(tmp_path)
    assert os.environ["RS_NEW"] == "a b" and os.environ["RS_SET"] == "from-shell"
    assert "RS_BLANK" not in os.environ


def test_missing_file_is_fine(tmp_path):
    load_env(tmp_path)


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="not a git checkout")
def test_git_ignores_env_but_not_the_example():
    ignored = lambda f: subprocess.run(["git", "check-ignore", "-q", f], cwd=REPO).returncode == 0  # noqa: E731
    assert ignored(".env") and not ignored(".env.example")


def test_example_has_no_values():
    lines = [x for x in (REPO / ".env.example").read_text().splitlines() if x and not x.startswith("#")]
    assert lines and all(x.endswith("=") for x in lines)
