"""Behaviour required by the take-home brief."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from thelawala_search.batch import run_batch
from thelawala_search.engine import get_engine, search
from thelawala_search.metrics import ndcg_at_k, precision_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
JUDGEMENTS = Path(__file__).resolve().parent / "judgements.json"


def engine():
    return get_engine()


def test_blank_query_returns_nothing():
    assert search("") == []
    assert search("   ") == []


def test_at_most_ten_real_skus():
    catalog = set(engine().skus)
    for query in ("milk", "rice", "oil", "atta", "chocolate"):
        found = search(query)
        assert 1 <= len(found) <= 10
        assert set(found) <= catalog
        assert len(found) == len(set(found))


def test_local_language_and_typos():
    milk = search("milk")
    assert search("paalu") == milk
    assert search("పాలు") == milk
    assert search("दूध") == milk
    assert search("kandi pappu")
    assert all("toor" in engine().names[engine().by_sku[sku]].lower() for sku in search("kandi pappu")[:5])
    assert "dal" in engine().names[engine().by_sku[search("kandi pappu")[0]]].lower()
    paneer = search("panner")
    assert paneer
    assert all("paneer" in engine().names[engine().by_sku[sku]].lower() for sku in paneer)
    chocolate = search("MILK CHOCOLAATE")
    assert chocolate
    top = engine().names[engine().by_sku[chocolate[0]]].lower()
    assert "milk" in top and "chocolate" in top


def test_brand_budget_size_and_cheap():
    godavari = engine().search_detailed("godavari milk")["results"]
    assert godavari
    assert godavari[0]["brand"] == "Godavari Dairy"
    assert "milk" in godavari[0]["name"].lower()

    oils = engine().search_detailed("oil under 200")["results"]
    assert oils
    assert all(row["price"] <= 200 for row in oils)
    assert all(row["category"] == "Oils & Ghee" for row in oils)

    ghee = engine().search_detailed("ghee under 500")["results"]
    assert ghee
    assert all(row["price"] <= 500 for row in ghee)
    assert all("ghee" in row["name"].lower() for row in ghee)

    atta = engine().search_detailed("atta 5kg")["results"]
    assert "atta" in atta[0]["name"].lower()
    assert engine().size_value[engine().by_sku[atta[0]["sku_id"]]] == 5000

    deccan = engine().search_detailed("deccan gold oil")["results"]
    assert deccan[0]["brand"] == "Deccan Gold"

    cheap = engine().search_detailed("cheap rice")["results"]
    prices = [row["price"] for row in cheap if row["in_stock"]]
    assert prices == sorted(prices)
    assert "rice" in cheap[0]["name"].lower()
    assert "flour" not in cheap[0]["name"].lower()


def test_unbranded_query_mixes_brands():
    # No single brand may own the page for a generic query.
    for query in ("milk", "rice", "oil", "curd"):
        rows = engine().search_detailed(query)["results"]
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["brand"]] = counts.get(row["brand"], 0) + 1
        assert max(counts.values()) <= 5, (query, counts)
        assert len(counts) >= 2, (query, counts)


def test_branded_query_keeps_single_brand():
    rows = engine().search_detailed("godavari milk")["results"]
    assert {row["brand"] for row in rows[:5]} == {"Godavari Dairy"}


def test_unknown_queries_are_empty():
    assert search("fish") == []
    assert search("phone recharge") == []
    assert search("xyz123random") == []


def test_in_stock_ranks_before_out_of_stock_and_discontinued_are_hidden():
    paneer = engine().search_detailed("panner")["results"]
    flags = [row["in_stock"] for row in paneer]
    assert True in flags and False in flags
    assert flags == sorted(flags, reverse=True)

    inventory = pd.read_csv(ROOT / "data" / "inventory.csv")
    discontinued = set(inventory.loc[inventory["status"].eq("discontinued"), "sku_id"].astype(str))
    assert discontinued.isdisjoint(engine().by_sku)
    catalog = pd.read_csv(ROOT / "data" / "catalog.csv")
    sample = catalog.loc[catalog["sku_id"].isin(discontinued)].iloc[0]
    assert sample["sku_id"] not in search(sample["name"])


def test_price_units_are_rupees():
    products = engine()
    # metro_feed 7800 paise is Rs 78, not Rs 7800.
    assert products._row(products.by_sku["MF10230"], 0)["price"] == 78.0
    # Apple rows on the other suppliers were stored in paise.
    assert products._row(products.by_sku["TW63512"], 0)["price"] == 222.64
    # A large rice bag is a real rupee price and must not be divided.
    # The other 25 kg bag at the same price is discontinued, so it is not searchable.
    assert products._row(products.by_sku["TW95086"], 0)["price"] == 1563.0


def test_missing_stock_stays_visible_as_out_of_stock():
    detailed = engine().search_detailed("panner")["results"]
    missing = next(row for row in detailed if row["sku_id"] == "TW50677")
    assert missing["availability"] == "Out of stock"


def test_batch_file_keeps_order_and_original_text(tmp_path: Path):
    source = tmp_path / "queries.txt"
    source.write_text("milk\n\nMILK CHOCOLAATE\nfish\n", encoding="utf-8")
    output = tmp_path / "out.jsonl"
    assert run_batch(source, output) == 4
    lines = output.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [row["query"] for row in rows] == ["milk", "", "MILK CHOCOLAATE", "fish"]
    assert rows[0]["results"] == search("milk")
    assert rows[1]["results"] == []
    assert rows[3]["results"] == []
    assert len(rows[2]["results"]) <= 10
    catalog = set(pd.read_csv(ROOT / "data" / "catalog.csv")["sku_id"])
    assert set(rows[2]["results"]) <= catalog


def test_checked_in_batch_output_matches_the_engine():
    fresh = ROOT / "results.fresh.jsonl"
    run_batch(ROOT / "queries.txt", fresh)
    try:
        assert (ROOT / "results.jsonl").read_text(encoding="utf-8") == fresh.read_text(encoding="utf-8")
    finally:
        fresh.unlink(missing_ok=True)


def test_hand_checked_relevance():
    labelled = json.loads(JUDGEMENTS.read_text(encoding="utf-8"))
    precisions = []
    recalls = []
    ndcgs = []
    for query, payload in labelled.items():
        found = search(query)
        relevant = set(payload["relevant"])
        grades = payload["grades"]
        precisions.append(precision_at_k(found, relevant))
        recalls.append(recall_at_k(found, relevant))
        ndcgs.append(ndcg_at_k(found, grades))
        assert precision_at_k(found, relevant) >= 0.8
    assert sum(precisions) / len(precisions) >= 0.9
    assert sum(ndcgs) / len(ndcgs) >= 0.9
    assert sum(recalls) / len(recalls) > 0
