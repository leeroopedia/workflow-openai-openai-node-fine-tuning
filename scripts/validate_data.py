#!/usr/bin/env python3
"""
Validate a JSONL training file without uploading.

Checks the file format against OpenAI fine-tuning requirements and
reports any errors found.

Usage:
    python scripts/validate_data.py --file data/train.jsonl
    python scripts/validate_data.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.prepare import validate_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--file",
        required=True,
        help="Path to the JSONL file to validate",
    )
    args = parser.parse_args()

    is_valid, errors = validate_jsonl(args.file)

    if is_valid:
        print(f"PASS: {args.file} is valid")
    else:
        print(f"FAIL: {args.file} has {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
