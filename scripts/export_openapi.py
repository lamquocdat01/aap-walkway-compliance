"""Write the OpenAPI document to docs/openapi.json (or verify it with --check)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from walkway.api import create_app

TARGET = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail when docs/openapi.json is stale")
    args = ap.parse_args()
    spec = json.dumps(create_app().openapi(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not TARGET.exists() or TARGET.read_text(encoding="utf-8") != spec:
            sys.exit("docs/openapi.json is out of date: run python scripts/export_openapi.py")
        print("docs/openapi.json is up to date")
        return
    TARGET.write_text(spec, encoding="utf-8")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
