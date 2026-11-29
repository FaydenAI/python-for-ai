import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).parent.parent


def test_gitignore_keeps_the_key_file_out():
    ignore = PROJECT / ".gitignore"
    assert ignore.exists(), "There is no .gitignore in the project's folder yet."
    assert ".env" in ignore.read_text().split(), ".gitignore needs a line that says .env"


@pytest.mark.skipif(not (PROJECT / ".git").exists(), reason="no Git repository here yet: git init makes one")
def test_the_key_file_was_never_committed():
    log = subprocess.run(["git", "log", "--all", "--name-only", "--format="],
                         cwd=PROJECT, capture_output=True, text=True, check=True)
    files = log.stdout.split()
    assert files, "No commit yet: git add, then git commit."
    assert ".env" not in files, (".env is in a commit. With a real key, you would make a new one now and turn the old one off. "
                                 "Here it is a stand-in: delete the .git folder, and start again from git init.")
