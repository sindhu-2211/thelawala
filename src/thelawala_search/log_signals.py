"""Trusted signals from past searches.

Only organic events that came from the search results page are kept.
Browse events and sponsored placements are ignored.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from thelawala_search.query_parser import parse_query

CLICK_WEIGHT = 1.0
CART_WEIGHT = 3.0


def load_signals(data_dir: Path) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    path = data_dir / "search_log.jsonl"
    affinity: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    popularity: dict[str, float] = defaultdict(float)
    if not path.exists():
        return {}, {}

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            parsed = parse_query(row.get("query") or "")
            if parsed.blank:
                continue
            for event in row.get("events") or []:
                if event.get("source") != "search" or event.get("sponsored"):
                    continue
                action = event.get("action")
                if action == "add_to_cart":
                    weight = CART_WEIGHT
                elif action == "click":
                    weight = CLICK_WEIGHT
                else:
                    continue
                sku = str(event.get("sku_id") or "").strip()
                if not sku:
                    continue
                affinity[parsed.text][sku] += weight
                popularity[sku] += weight

    compact = {query: dict(scores) for query, scores in affinity.items()}
    return compact, dict(popularity)
