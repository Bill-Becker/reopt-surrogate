"""Settings and secrets from a .env file (see .env.example). The file is never committed."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[2]


def load_env(*folders: Path) -> None:
    """Read .env from the repo folder, then the current folder. Variables already set win; blank lines are ignored."""
    for folder in folders or (REPO, Path.cwd()):
        for key, value in dotenv_values(folder / ".env").items():
            if value and not os.environ.get(key):
                os.environ[key] = value
