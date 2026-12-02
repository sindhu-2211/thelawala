"""Index build and search time on a 20,000 product catalog."""

from __future__ import annotations

import time
import tracemalloc

import pandas as pd

from thelawala_search.engine import SearchEngine, get_engine


def test_twenty_thousand_products_stay_fast():
    base = get_engine().frame
    parts = []
    for copy_id in range(20):
        part = base.copy()
        part["sku_id"] = part["sku_id"].astype(str) + f"-{copy_id}"
        parts.append(part)
    large = pd.concat(parts, ignore_index=True).iloc[:20000].reset_index(drop=True)
    assert len(large) == 20000

    tracemalloc.start()
    started = time.perf_counter()
    engine = SearchEngine(frame=large, use_logs=False)
    build_seconds = time.perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    timings = []
    for query in ("milk", "godavari milk", "oil under 200", "atta 5kg", "paalu"):
        tick = time.perf_counter()
        found = engine.search(query)
        timings.append(time.perf_counter() - tick)
        assert len(found) <= 10

    median = sorted(timings)[len(timings) // 2]
    assert build_seconds < 20
    # Threshold is loose on purpose: the rules loop is pure Python and
    # timings vary between machines.
    assert median < 0.1
    assert peak < 500 * 1024 * 1024
