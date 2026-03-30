#!/usr/bin/env python3
"""Download benchmark datasets and training data references.

This script fetches the benchmark test sets and (optionally) training data
cluster representatives needed to run the contamination audit.

Usage:
    python scripts/download_data.py --benchmarks tape flip proteingym
    python scripts/download_data.py --training-refs esm2 progen2
    python scripts/download_data.py --all
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data/raw")


BENCHMARK_URLS = {
    "tape": {
        "repo": "https://github.com/songlab-cal/tape.git",
        "type": "git",
        "description": "TAPE benchmark (fluorescence, stability, remote homology, SS, contact)",
    },
    "flip": {
        "repo": "https://github.com/J-SNACKKB/FLIP.git",
        "type": "git",
        "description": "FLIP fitness landscape benchmark",
    },
    "proteingym": {
        "url": "https://marks.hms.harvard.edu/proteingym/DMS_substitutions.csv",
        "type": "http",
        "description": "ProteinGym variant effect prediction",
    },
    "bprna": {
        "url": "https://bprna.cgrb.oregonstate.edu/bpRNA_dataset.tar.gz",
        "type": "http",
        "description": "bpRNA secondary structure benchmark",
    },
}


def download_benchmark(name: str) -> None:
    """Download a specific benchmark dataset."""
    if name not in BENCHMARK_URLS:
        logger.warning("Unknown benchmark: %s", name)
        return

    info = BENCHMARK_URLS[name]
    target_dir = DATA_DIR / name
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s: %s", name, info["description"])

    if info["type"] == "git":
        if (target_dir / ".git").exists():
            logger.info("%s already cloned, pulling latest...", name)
            subprocess.run(["git", "-C", str(target_dir), "pull"], check=False)
        else:
            subprocess.run(
                ["git", "clone", "--depth", "1", info["repo"], str(target_dir)],
                check=True,
            )
    elif info["type"] == "http":
        import requests

        url = info["url"]
        filename = url.split("/")[-1]
        filepath = target_dir / filename

        if filepath.exists():
            logger.info("%s already exists, skipping", filepath)
            return

        logger.info("Downloading %s...", url)
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        if filename.endswith(".tar.gz"):
            subprocess.run(["tar", "xzf", str(filepath), "-C", str(target_dir)], check=True)

    logger.info("Downloaded %s to %s", name, target_dir)


def download_training_references(model: str) -> None:
    """Download cluster representative sequences for a model's training data.

    Since full training databases (UniRef50 = ~50M sequences) are too large
    for quick auditing, we use pre-clustered representative sequences.
    """
    target_dir = DATA_DIR / "training" / model
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Training data for %s should be placed in %s\n"
        "  For UniRef50: https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/\n"
        "  For UniRef90: https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/\n"
        "  Consider using cluster representatives for faster auditing.",
        model,
        target_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download data for contamination audit")
    parser.add_argument(
        "--benchmarks",
        nargs="*",
        choices=list(BENCHMARK_URLS.keys()),
        help="Benchmarks to download",
    )
    parser.add_argument(
        "--training-refs",
        nargs="*",
        help="Models to download training data references for",
    )
    parser.add_argument("--all", action="store_true", help="Download everything")

    args = parser.parse_args()

    if args.all or args.benchmarks:
        benchmarks = list(BENCHMARK_URLS.keys()) if args.all else (args.benchmarks or [])
        for name in benchmarks:
            try:
                download_benchmark(name)
            except Exception as e:
                logger.error("Failed to download %s: %s", name, e)

    if args.all or args.training_refs:
        models = args.training_refs or ["esm2", "progen2", "prottrans_t5"]
        for model in models:
            download_training_references(model)


if __name__ == "__main__":
    main()
