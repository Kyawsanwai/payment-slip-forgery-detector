#!/usr/bin/env python3
"""Generate anonymized synthetic e-wallet receipts with pixel-level tamper masks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic tampered payment receipt dataset.")
    parser.add_argument("--out", type=str, default="data/synthetic", help="Output directory")
    parser.add_argument("--count", type=int, default=300, help="Total receipts (50%% authentic, 50%% forged)")
    parser.add_argument("--template", type=str, default="kbz_style", choices=["kbz_style", "generic", "all"], help="Receipt UI template style")
    parser.add_argument("--realistic-flat", action="store_true", help="Use pure #FFFFFF background and multi-resolution phone sizes (for real-world neural training)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    meta_path = generate_dataset(
        args.out,
        count=args.count,
        seed=args.seed,
        template=args.template,
        realistic_flat=args.realistic_flat,
    )
    mode = "realistic-flat" if args.realistic_flat else "standard"
    print(f"Generated {args.count} anonymized receipts ({args.template}, {mode}) -> {meta_path}")


if __name__ == "__main__":
    main()
