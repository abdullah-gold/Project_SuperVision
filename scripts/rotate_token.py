#!/usr/bin/env python3
"""Rotate the local API token in ``.env`` without printing the new secret.

Usage:
    uv run python scripts/rotate_token.py [--env-file .env]

The rewrite is atomic, preserves all other lines/comments, and leaves ``.env`` mode
0600. Restart the server and update the token in the Android app Settings afterwards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.security import update_env_token


def main() -> int:
    parser = argparse.ArgumentParser(description="Rotate SUPERVISION_API_TOKEN in .env.")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=PROJECT_ROOT / ".env",
        help="Path to the env file (default: repository .env).",
    )
    args = parser.parse_args()
    try:
        result = update_env_token(args.env_file)
    except (OSError, ValueError) as exc:
        print(f"Token rotation failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(
        f"Rotated SUPERVISION_API_TOKEN in {result['path']} "
        f"(fingerprint={result['fingerprint']}, length={result['length']}, mode={result['mode']})."
    )
    print("Restart the server, then update the API token in the Android app Settings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
