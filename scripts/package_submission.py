"""Package source, executed notebook and complete artifacts, excluding caches and weights."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


def package(output: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Write the ZIP outside the project directory")
    excluded_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".cache", "data", ".ipynb_checkpoints"}
    excluded_suffixes = {".pt", ".pth", ".safetensors", ".bin", ".pyc", ".pyo", ".arrow", ".parquet"}
    paths = [path for path in sorted(root.rglob("*")) if path.is_file()
             and not any(part in excluded_dirs for part in path.relative_to(root).parts)
             and path.suffix not in excluded_suffixes]
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive integrity check failed")
    return {"path": str(output), "files": len(paths), "size_bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "hw3_nlp_474321_completed.zip")
    args = parser.parse_args()
    print(package(args.output))


if __name__ == "__main__":
    main()
