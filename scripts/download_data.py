#!/usr/bin/env python3
"""
Download The Movies Dataset — only the files used by this project.

Default keeps: ratings_small.csv, links_small.csv, movies_metadata.csv, credits.csv, keywords.csv
Default skips / removes: ratings.csv (~700MB), links.csv, and any other unused files.

--full additionally fetches the FULL ratings.csv (~710 MB, ~26M ratings) and links.csv (~1 MB)
used by the full-dataset mode (src/full/). The small-data files are kept as well, so both
modes can run from the same data/raw/ directory.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"

HF_BASE = "https://huggingface.co/datasets/jamil1016/Movie_Dataset/resolve/main"
KAGGLE_DATASET = "rounakbanik/the-movies-dataset"

# Only these files are required for preprocessing / experiments in this repo.
REQUIRED_FILES = (
    "ratings_small.csv",
    "links_small.csv",
    "movies_metadata.csv",
    "credits.csv",
    "keywords.csv",
)

# Extra files for the full-dataset mode (--full).
FULL_FILES = (
    "ratings.csv",
    "links.csv",
)

# Large or optional files we never keep after a default (small-data) download.
UNUSED_FILES = FULL_FILES


def prune_data_dir(dest: Path, keep: tuple[str, ...] = REQUIRED_FILES) -> None:
    """Delete any file in dest that is not in keep (frees disk after Kaggle full unzip)."""
    keep_set = set(keep)
    if not dest.exists():
        return
    for path in dest.iterdir():
        if not path.is_file():
            continue
        if path.name in keep_set:
            continue
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"prune: removing unused {path.name} ({size_mb:.1f} MB)")
        path.unlink()


def download_hf(files: list[str], dest: Path) -> None:
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    for name in files:
        url = f"{HF_BASE}/{name}"
        target = dest / name
        if target.exists():
            print(f"skip existing {target}")
            continue
        print(f"downloading {url}")
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(target)
        print(f"saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    prune_data_dir(dest, keep=tuple(files))


def download_kaggle_files(dataset: str, dest: Path, files: list[str]) -> None:
    """Download individual dataset files (no full-dataset zip)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = dest / name
        if target.exists():
            print(f"skip existing {target}")
            continue
        print(f"kaggle: fetching {name}")
        subprocess.check_call(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                dataset,
                "-f",
                name,
                "-p",
                str(dest),
            ]
        )
        zip_path = dest / f"{name}.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(dest)
            zip_path.unlink()
        if not target.exists():
            print(f"warning: expected {target} after download", file=sys.stderr)
    prune_data_dir(dest, keep=tuple(files))


def print_disk_hint(full: bool = False) -> None:
    if full:
        print(
            "\nDisk (approx.): ~230 MB small-data files + ~710 MB ratings.csv + ~1 MB links.csv "
            "= ~0.95 GB in data/raw/.\n"
            "RAM (approx.): full mode streams ratings.csv in chunks with compact dtypes; "
            "peak ~5-7 GB for Exp1 (see README 'Full dataset').\n"
        )
        return
    print(
        "\nDisk (approx.): ~230 MB in data/raw/ with REQUIRED_FILES only "
        "(credits.csv is the largest ~180–190 MB). "
        "Optional ratings.csv adds ~700 MB — not downloaded by this script.\n"
        "RAM (approx.): 2–4 GB for full Exp1 on ratings_small "
        "(item–item similarity matrix is the main peak).\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("auto", "kaggle", "huggingface"),
        default="auto",
        help="auto: Kaggle CLI if available, else Hugging Face mirror",
    )
    parser.add_argument("--out", type=Path, default=DATA_RAW)
    parser.add_argument(
        "--files",
        nargs="*",
        default=list(REQUIRED_FILES),
        help="Subset of files to fetch (default: project-required only)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also fetch full ratings.csv (~710 MB) + links.csv for the full-dataset mode "
        "(Hugging Face mirror; with Kaggle CLI the same files are fetched)",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Do not delete other files already present in --out",
    )
    args = parser.parse_args()
    if args.full:
        args.files = list(dict.fromkeys([*args.files, *FULL_FILES]))

    invalid = [f for f in args.files if f not in REQUIRED_FILES and f not in UNUSED_FILES]
    if invalid:
        print(
            "warning: non-standard file names requested:",
            ", ".join(invalid),
            file=sys.stderr,
        )

    source = args.source
    if source == "auto":
        source = "kaggle" if shutil.which("kaggle") else "huggingface"
        print(f"auto-selected source: {source}")

    if source == "kaggle":
        if not shutil.which("kaggle"):
            print(
                "Kaggle CLI not found. Use: pip install kaggle, configure ~/.kaggle/kaggle.json\n"
                "Or: python scripts/download_data.py --source huggingface",
                file=sys.stderr,
            )
            return 1
        download_kaggle_files(KAGGLE_DATASET, args.out, args.files)
    else:
        download_hf(args.files, args.out)

    if args.no_prune:
        print("--no-prune: leaving other files in", args.out)
    else:
        prune_data_dir(args.out, keep=tuple(args.files))

    print("Done. Raw data in", args.out)
    print_disk_hint(args.full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())