"""Prepare the Panda assets from MuJoCo Menagerie or a local model directory."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REV = "79a68d43c43bf2a2b281495be4c0fe7759506db2"
URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
TARGET = Path(__file__).resolve().parent / "model"


def install(source):
    assets = [p for p in (source / "assets").rglob("*") if p.is_file()]
    if not assets:
        raise SystemExit("Missing Panda assets directory")
    files = [source / "panda.xml", source / "scene.xml", *assets]
    for p in files:
        dest = TARGET / p.relative_to(source)
        if dest.exists() and dest.read_bytes() != p.read_bytes():
            raise SystemExit(f"Existing model differs: {dest}")
    for p in files:
        dest = TARGET / p.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(p, dest)
    print("Panda model ready:", TARGET)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        install(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                subprocess.run(["git", *args], cwd=tmp, check=True)
            git("init", "-q")
            git("remote", "add", "origin", URL)
            git("fetch", "--depth=1", "--filter=blob:none", "origin", REV)
            git("checkout", REV, "--", "franka_emika_panda")
            install(Path(tmp) / "franka_emika_panda")
