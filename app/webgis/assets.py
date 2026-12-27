"""Validate the public-mode runtime pack before loading any model or map."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "configs/runtime_files.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=2)
def verify_assets(root, pinned=None):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Runtime assets are missing. See docs/DATA_ACCESS.md.")
    manifest = root / "assets.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Runtime assets need a regular assets.json manifest.")
    if pinned and digest(manifest) != pinned:
        raise ValueError("Runtime manifest SHA-256 mismatch.")
    files = json.loads(manifest.read_text())["files"]
    required = set(json.loads(CONTRACT.read_text())["required_files"])
    paths = list(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Symbolic links are forbidden in the runtime pack.")
    actual = {p.relative_to(root).as_posix() for p in paths if p.is_file()} - {"assets.json"}
    if actual != required or set(files) != required:
        raise ValueError("Unexpected or missing files in the runtime pack.")
    for name in sorted(required):
        if not re.fullmatch(r"[a-f0-9]{64}", files[name]) or digest(root / name) != files[name]:
            raise ValueError(f"Runtime asset SHA-256 mismatch: {name}")
    return files
