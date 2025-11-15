#!/usr/bin/env python3
"""
Utility script to download the MNIST dataset ahead of time.
"""

import argparse
from pathlib import Path

from torchvision import datasets


def download_mnist(target_dir: Path) -> None:
    datasets.MNIST(root=target_dir, train=True, download=True)
    datasets.MNIST(root=target_dir, train=False, download=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data"),
        help="Directory to store the MNIST dataset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    download_mnist(args.data_dir)


if __name__ == "__main__":
    main()

