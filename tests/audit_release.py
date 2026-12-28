"""Hash and check the explicitly reviewed release tree without initializing Git."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {".dockerignore", ".gitattributes", ".gitignore", ".zenodo.json", "CITATION.cff", "Dockerfile",
              "LICENSE", "README.md", "host-start.sh", "render.yaml",
              "requirements-notebooks.txt", "requirements.txt", "run-local.sh", "streamlit_app.py",
              "packages.txt", ".streamlit/config.toml"}
TEXT_TYPES = {".py", ".md", ".json", ".yaml", ".cff", ".html", ".css", ".js", ".csv", ".ipynb", ".txt", ".sh", ".toml"}
DATA = {"evidence/feature_dictionary.json", "evidence/feature_coverage.json", "evidence/coverage_summary.json",
        "evidence/global_moran_results.csv", "evidence/model_comparison_by_fold.csv",
        "evidence/model_comparison_pooled.csv", "evidence/model_summary.json", "evidence/overview.json",
        "evidence/shap_importance.csv", "evidence/spatial_summary.json"}
FIGURES = {"figures/02-interactive-gis-map.png", "figures/08-land-price-index.png",
           "figures/model_comparison.png", "figures/shap_oof_importance.png"}
PATTERNS = re.compile(rb"/(?:Users|home)/[A-Za-z0-9._-]+/|[A-Z]:\\Users\\|"
                      rb"https?://(?:[a-z]+\.)?(?:sahibinden|hepsiemlak|emlakjet)\.com/|"
                      rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|"
                      rb"AKIA[A-Z0-9]{16}|github_pat_[A-Za-z0-9_]{45,}|doi\.org/10\.5281/zenodo\.\d+")


def classification(path):
    name, folder = path.as_posix(), path.parts[0]
    if name in ROOT_FILES:
        return "Repository metadata, launcher or dependencies"
    if name in DATA:
        return "Approved-method aggregate or data dictionary"
    if name in FIGURES:
        return "Reviewed figure without individual listing details"
    if folder == "app" and path.parts[:4] == ("app", "webgis", "assets", "leaflet"):
        if path.name == "LICENSE" or path.suffix in (".css", ".js", ".png"):
            return "Redistributed Leaflet dependency with BSD notice"
    if folder in {"app", "src", "science", "tests"} and path.suffix in (".py", ".html", ".js"):
        return "Reviewed source without embedded source records"
    if folder == "configs" and path.suffix == ".json":
        return "Approved rule and runtime configuration"
    if folder == "docs" and path.suffix == ".md":
        return "Reviewed documentation"
    if folder == "notebooks" and path.suffix == ".ipynb":
        return "Unexecuted notebook source"
    raise ValueError(f"File outside release classes: {name}")


def collect():
    result = {}
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] == ".git":
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {relative}")
        if path.is_dir():
            continue
        # A manually initialized review workspace may have local test-only caches.
        if any(part.startswith(".venv") or part in {".pytest_cache", "__pycache__"} for part in relative.parts):
            continue
        category = classification(relative)
        data = path.read_bytes()
        if len(data) > 50 * 1024**2:
            raise ValueError(f"Large release candidate: {relative}")
        if path.suffix in TEXT_TYPES or path.name in ROOT_FILES:
            if PATTERNS.search(data):
                raise ValueError(f"Review sensitive content in {relative}")
        if path.suffix == ".ipynb":
            for cell in json.loads(data)["cells"]:
                if cell.get("outputs") or cell.get("execution_count") is not None:
                    raise ValueError(f"Executed notebook output: {relative}")
        result[relative.as_posix()] = {"bytes": len(data),
                                      "sha256": hashlib.sha256(data).hexdigest(),
                                      "review": category}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    files = collect()
    if args.write:
        if args.write.resolve().is_relative_to(ROOT):
            p.error("Write the manifest outside the staged repository.")
        result = {"status": "local_review_candidate_pending_publication_approval",
                  "runtime_pack_included": False, "raw_and_listing_level_data_included": False,
                  "candidate_file_count": len(files), "candidate_bytes": sum(x["bytes"] for x in files.values()),
                  "files": files}
        args.write.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    elif json.loads(args.verify.read_text())["files"] != files:
        raise SystemExit("Release inventory drift. Re-review modified files.")
    print(f"PASS release checks for {len(files)} files")


if __name__ == "__main__":
    main()
