"""Run many searches and write one JSON object per query."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow "python src/thelawala_search/batch.py ..." from the project root
# even when the package is not installed.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thelawala_search.engine import get_engine


def run_batch(input_path: Path, output_path: Path) -> int:
    queries = input_path.read_text(encoding="utf-8").splitlines()
    engine = get_engine()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for query in queries:
            payload = {"query": query, "results": engine.search(query)}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(queries)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search one query per line and write JSONL.")
    parser.add_argument("input", type=Path, help="Text file with one query per line")
    parser.add_argument("output", type=Path, help="JSONL file to write")
    args = parser.parse_args(argv)
    count = run_batch(args.input, args.output)
    print(f"Wrote {count} searches to {args.output}")


if __name__ == "__main__":
    main()
