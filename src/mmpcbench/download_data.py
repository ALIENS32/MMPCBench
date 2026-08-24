"""CLI for downloading the released MMPCBench benchmark."""

from __future__ import annotations

import argparse

from .config import load_config
from .data import download_benchmark


def main() -> None:
    """Download benchmark records and images."""
    parser = argparse.ArgumentParser(description="Download MMPCBench data")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--subtypes", nargs="+", help="Only download selected benchmark subtypes")
    args = parser.parse_args()
    config = load_config(args.config, require_credentials=False)
    if args.subtypes:
        config["SUBTYPE_NAME_LIST"] = args.subtypes
    download_benchmark(config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
