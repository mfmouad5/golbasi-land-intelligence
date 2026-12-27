"""Set up a fresh reproduction work area linked to an authorized handover."""
import argparse
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handover", required=True, type=Path)
    p.add_argument("--destination", required=True, type=Path)
    args = p.parse_args()
    source = args.handover.resolve()
    target = args.destination.resolve()
    staging = Path(__file__).resolve().parents[1]
    if target.name != "Codex_Golbasi_Handover" or target.is_relative_to(source) or target.is_relative_to(staging):
        p.error("Use a fresh external destination named Codex_Golbasi_Handover.")
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    for folder in ("approved_snapshot", "source_documents"):
        (target / folder).symlink_to(source / folder, target_is_directory=True)
    for name in ("INPUT_MANIFEST.json", "preflight_handover.py"):
        shutil.copyfile(source / name, target / name)
    work = target / "work"
    for name in ("stage5", "stage6", "inventory", "reproducibility", "tests"):
        (work / name).mkdir(parents=True)
    for name in ("src", "configs"):
        shutil.copytree(source / "work" / name, work / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("requirements.txt", "inventory/file_inventory.csv",
                 "reproducibility/original_run_hashes.json", "reproducibility/verify_reproduction.py",
                 "tests/verify_run.py", "stage6/scenarios_approved.json"):
        shutil.copyfile(source / "work" / name, work / name)
    (work / "stage5/step5-run-01").symlink_to(source / "work/stage5/step5-run-01", target_is_directory=True)
    print(work)


if __name__ == "__main__":
    main()
