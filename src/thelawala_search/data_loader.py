"""Load the catalog and inventory, then make prices and pack sizes comparable."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from thelawala_search.query_parser import content_tokens

# metro_feed stores paise. A few apple rows on the other suppliers do too.
PAISE_PRICE_CUTOFF = 10_000

_UNIT = {
    "kg": ("weight", 1000.0),
    "kgs": ("weight", 1000.0),
    "kilogram": ("weight", 1000.0),
    "kilograms": ("weight", 1000.0),
    "g": ("weight", 1.0),
    "gm": ("weight", 1.0),
    "gms": ("weight", 1.0),
    "gram": ("weight", 1.0),
    "grams": ("weight", 1.0),
    "ml": ("volume", 1.0),
    "l": ("volume", 1000.0),
    "ltr": ("volume", 1000.0),
    "litre": ("volume", 1000.0),
    "liter": ("volume", 1000.0),
    "litres": ("volume", 1000.0),
    "liters": ("volume", 1000.0),
    "pc": ("count", 1.0),
    "pcs": ("count", 1.0),
    "piece": ("count", 1.0),
    "pieces": ("count", 1.0),
    "nos": ("count", 1.0),
}

_SIZE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kgs|kilograms|kilogram|kg|grams|gram|gms|gm|g|litres|liters|litre|liter|ltr|ml|l|pieces|piece|pcs|pc|nos)\b",
    re.IGNORECASE,
)
_PACK_RE = re.compile(r"pack of\s*(\d+)", re.IGNORECASE)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    return project_root() / "data"


def parse_size(size: str) -> tuple[float | None, str | None]:
    """Return (base units, family). Weight is grams, volume is ml, count is pieces."""
    text = "" if size is None else str(size)
    match = _SIZE_RE.search(text)
    if match:
        amount = float(match.group(1))
        family, factor = _UNIT[match.group(2).lower()]
        return amount * factor, family
    pack = _PACK_RE.search(text)
    if pack:
        return float(pack.group(1)), "count"
    return None, None


def normalize_prices(frame: pd.DataFrame) -> pd.Series:
    price = pd.to_numeric(frame["price"], errors="coerce")
    supplier = frame["supplier"].astype(str).str.strip()
    metro = supplier.eq("metro_feed")
    other_paise = ~metro & price.ge(PAISE_PRICE_CUTOFF)
    price = price.mask(metro | other_paise, price / 100.0)
    return price.round(2)


def load_catalog(data_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Return sellable products and a short report of what the cleaning changed."""
    data_dir = data_dir or default_data_dir()
    catalog = pd.read_csv(data_dir / "catalog.csv")
    inventory = pd.read_csv(data_dir / "inventory.csv")

    for column in ("sku_id", "name", "brand", "category", "size", "supplier", "description"):
        catalog[column] = catalog[column].fillna("").astype(str).str.strip()
    inventory["sku_id"] = inventory["sku_id"].fillna("").astype(str).str.strip()
    inventory["status"] = inventory["status"].fillna("").astype(str).str.strip().str.lower()
    inventory["restock_eta"] = inventory["restock_eta"].fillna("").astype(str).str.strip()
    inventory["stock_qty"] = pd.to_numeric(inventory["stock_qty"], errors="coerce")

    discontinued_ids = set(inventory.loc[inventory["status"].eq("discontinued"), "sku_id"])
    inv_ids = set(inventory["sku_id"])
    cat_ids = set(catalog["sku_id"])

    merged = catalog.merge(
        inventory[["sku_id", "stock_qty", "status", "restock_eta"]],
        on="sku_id",
        how="left",
    )
    merged = merged.loc[~merged["sku_id"].isin(discontinued_ids)].copy()
    merged["price"] = normalize_prices(merged)
    parsed = merged["size"].map(parse_size)
    merged["size_value"] = [item[0] for item in parsed]
    merged["size_family"] = [item[1] for item in parsed]
    merged["status"] = merged["status"].fillna("")
    merged["in_stock"] = merged["status"].eq("active") & merged["stock_qty"].fillna(0).gt(0)
    merged["restock_eta"] = merged["restock_eta"].fillna("").astype(str).str.strip()
    merged.loc[merged["restock_eta"].eq(""), "restock_eta"] = pd.NA

    merged["name_tokens"] = merged["name"].map(content_tokens)
    merged["brand_tokens"] = merged["brand"].map(content_tokens)
    merged["category_tokens"] = merged["category"].map(content_tokens)
    merged["description_tokens"] = merged["description"].map(content_tokens)

    report = {
        "catalog_rows": int(len(catalog)),
        "inventory_rows": int(len(inventory)),
        "discontinued_dropped": int(len(discontinued_ids & cat_ids)),
        "catalog_missing_stock": int(len(cat_ids - inv_ids)),
        "inventory_without_catalog": int(len(inv_ids - cat_ids)),
        "sellable_rows": int(len(merged)),
        "out_of_stock": int((~merged["in_stock"]).sum()),
    }
    merged = merged.reset_index(drop=True)
    return merged, report
