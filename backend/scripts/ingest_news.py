"""Fetch official news metadata into the isolated local observatory store."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import load_backend_env  # noqa: E402
from news_service import ingest_news  # noqa: E402
from news_sources import source_catalog  # noqa: E402


def main() -> int:
    load_backend_env()
    parser = argparse.ArgumentParser(description="Importa metadata de fuentes oficiales al observatorio local.")
    parser.add_argument("--source", action="append", dest="sources", choices=[item["key"] for item in source_catalog()])
    parser.add_argument("--limit", type=int, default=20, help="Máximo de registros por fuente (1-100).")
    parser.add_argument("--json", action="store_true", help="Imprime el resultado como JSON.")
    args = parser.parse_args()
    result = ingest_news(args.sources, limit_per_source=args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2, sort_keys=True, default=str))
    return 1 if result["errors"] and not result["inserted"] and not result["duplicates"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
