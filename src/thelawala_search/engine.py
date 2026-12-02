"""Field-weighted BM25 search with grocery ranking rules."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from thelawala_search.data_loader import load_catalog
from thelawala_search.log_signals import load_signals
from thelawala_search.query_parser import (
    FLAVOUR_WORDS,
    OWN_BRANDS,
    WORDS,
    ParsedQuery,
    content_tokens,
    detect_brand,
    parse_query,
)

NAME_WEIGHT = 3.0
BRAND_WEIGHT = 2.0
CATEGORY_WEIGHT = 1.0
DESCRIPTION_WEIGHT = 1.0
FUZZY_CUTOFF = 82
BRAND_MATCH = 4.5
BRAND_MISS = 2.0
OWN_BRAND_BOOST = 0.45
SIZE_CLOSE = 2.2
SIZE_NEAR = 0.8
PLAIN_MILK = 3.2
MILK_UNRELATED_PENALTY = 4.0
MILK_VARIANT_PENALTY = 9.0
LOOSE_PENALTY = 4.0
MISSING_PRODUCT_WORD = 8.0
K1 = 1.5
B = 0.75


class FieldIndex:
    """Okapi BM25 over one product field. Scores are accumulated with NumPy."""

    def __init__(self, documents: list[list[str]]):
        self.doc_count = len(documents)
        self.doc_len = np.asarray([len(doc) for doc in documents], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.doc_count else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0
        buckets: dict[str, list[tuple[int, int]]] = {}
        for index, tokens in enumerate(documents):
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, freq in counts.items():
                buckets.setdefault(token, []).append((index, freq))
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        for token, pairs in buckets.items():
            indexes = np.asarray([pair[0] for pair in pairs], dtype=np.int32)
            freqs = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
            self.postings[token] = (indexes, freqs)
            doc_freq = float(len(pairs))
            self.idf[token] = math.log(1.0 + (self.doc_count - doc_freq + 0.5) / (doc_freq + 0.5))

    def add(self, tokens: list[str], weight: float, scores: np.ndarray) -> None:
        seen: set[str] = set()
        for token in tokens:
            if token in seen or token not in self.postings:
                continue
            seen.add(token)
            indexes, freqs = self.postings[token]
            lengths = self.doc_len[indexes]
            denom = freqs + K1 * (1.0 - B + B * lengths / self.avgdl)
            scores[indexes] += weight * self.idf[token] * (freqs * (K1 + 1.0) / denom)


class SearchEngine:
    def __init__(self, frame: pd.DataFrame | None = None, data_dir: Path | None = None, use_logs: bool = True):
        started = time.perf_counter()
        if frame is None:
            frame, self.report = load_catalog(data_dir)
        else:
            frame = frame.reset_index(drop=True).copy()
            self.report = {"sellable_rows": int(len(frame))}
        self.frame = frame
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parents[2] / "data"
        self.n = len(frame)
        self.skus = frame["sku_id"].tolist()
        self.names = frame["name"].tolist()
        self.fuzzy_names = [name.casefold() for name in self.names]
        self.brands = frame["brand"].tolist()
        self.categories = frame["category"].tolist()
        self.sizes = frame["size"].tolist()
        self.prices = frame["price"].to_numpy(dtype=np.float64)
        self.in_stock = frame["in_stock"].to_numpy(dtype=bool)
        self.size_value = pd.to_numeric(frame["size_value"], errors="coerce").to_numpy(dtype=np.float64)
        self.size_family = frame["size_family"].tolist()
        self.restock = [_clean_eta(value) for value in frame["restock_eta"].tolist()]
        self.name_tokens = frame["name_tokens"].tolist()
        self.brand_names = sorted(set(self.brands))
        self.name_index = FieldIndex(self.name_tokens)
        self.brand_index = FieldIndex(frame["brand_tokens"].tolist())
        self.category_index = FieldIndex(frame["category_tokens"].tolist())
        self.description_index = FieldIndex(frame["description_tokens"].tolist())
        vocab = set(self.name_index.postings) | set(self.brand_index.postings) | set(WORDS)
        for replacement in WORDS.values():
            vocab.update(replacement.split())
        self.correction_vocab = sorted(vocab)
        if use_logs:
            self.query_affinity, self.popularity = load_signals(self.data_dir)
        else:
            self.query_affinity, self.popularity = {}, {}
        self.by_sku = {sku: index for index, sku in enumerate(self.skus)}
        self.index_seconds = time.perf_counter() - started

    def search(self, query: str) -> list[str]:
        return [row["sku_id"] for row in self.search_detailed(query)["results"]]

    def search_detailed(self, query: str) -> dict:
        started = time.perf_counter()
        parsed = self._prepare(query)
        if parsed.blank:
            elapsed = (time.perf_counter() - started) * 1000.0
            return {"query": query, "parsed": _parsed_view(parsed), "results": [], "elapsed_ms": elapsed}

        scores = np.zeros(self.n, dtype=np.float64)
        self.name_index.add(parsed.tokens, NAME_WEIGHT, scores)
        self.brand_index.add(parsed.tokens, BRAND_WEIGHT, scores)
        self.category_index.add(parsed.tokens, CATEGORY_WEIGHT, scores)
        self.description_index.add(parsed.tokens, DESCRIPTION_WEIGHT, scores)
        if not np.any(scores > 0):
            self._fuzzy_fill(parsed.text, scores)

        strict: list[tuple[int, float, bool]] = []
        loose_rows: list[tuple[int, float, bool]] = []
        for index in np.flatnonzero(scores > 0):
            index = int(index)
            extra, loose = self._rules(parsed, index)
            final = float(scores[index] + extra)
            if final <= 0:
                continue
            price = float(self.prices[index])
            if parsed.max_price is not None and not (price <= parsed.max_price):
                continue
            if parsed.min_price is not None and not (price >= parsed.min_price):
                continue
            (loose_rows if loose else strict).append((index, final, loose))
        # A loose match is a different product that shares a word, such as
        # milk powder for "milk" or besan for "deccan gold oil".
        # Show those only when nothing matches the actual request.
        ranked = strict or loose_rows

        def price_key(index: int) -> float:
            price = float(self.prices[index])
            return price if not math.isnan(price) else 1e18

        if parsed.cheap:
            ranked.sort(key=lambda item: (
                0 if self.in_stock[item[0]] else 1,
                item[2],
                price_key(item[0]),
                -item[1],
                self.skus[item[0]],
            ))
        else:
            ranked.sort(key=lambda item: (
                0 if self.in_stock[item[0]] else 1,
                -item[1],
                price_key(item[0]),
                self.skus[item[0]],
            ))

        # For an unbranded query, no single brand should own the page.
        # At most five of the top ten come from one brand; deferred rows
        # are added back only if the list would otherwise stay short.
        per_brand_cap = 10 if parsed.brand else 5
        selected: list[tuple[int, float, bool]] = []
        deferred: list[tuple[int, float, bool]] = []
        brand_counts: dict[str, int] = {}
        for item in ranked:
            if len(selected) >= 10:
                break
            brand = self.brands[item[0]]
            if brand_counts.get(brand, 0) >= per_brand_cap:
                deferred.append(item)
                continue
            brand_counts[brand] = brand_counts.get(brand, 0) + 1
            selected.append(item)
        for item in deferred:
            if len(selected) >= 10:
                break
            selected.append(item)
        results = [self._row(index, final) for index, final, _loose in selected]

        elapsed = (time.perf_counter() - started) * 1000.0
        return {"query": query, "parsed": _parsed_view(parsed), "results": results, "elapsed_ms": elapsed}

    def _prepare(self, query: str) -> ParsedQuery:
        parsed = parse_query(query, self.brand_names)
        if parsed.blank:
            return parsed
        tokens = self._correct_tokens(parsed.tokens)
        if tokens == parsed.tokens:
            return parsed
        return replace(
            parsed,
            text=" ".join(tokens),
            tokens=tokens,
            brand=detect_brand(tokens, self.brand_names),
            flavour_intent="milk" in tokens and any(token in FLAVOUR_WORDS for token in tokens),
            blank=not tokens,
        )

    def _correct_tokens(self, tokens: list[str]) -> list[str]:
        corrected: list[str] = []
        searchable = set(self.name_index.postings) | set(self.brand_index.postings)
        for token in tokens:
            if token in searchable or len(token) < 4:
                corrected.append(token)
                continue
            match = process.extractOne(
                token,
                self.correction_vocab,
                scorer=fuzz.ratio,
                score_cutoff=FUZZY_CUTOFF,
            )
            if not match or abs(len(match[0]) - len(token)) > 2:
                corrected.append(token)
                continue
            replacement = WORDS.get(match[0], match[0])
            corrected.extend(part for part in replacement.split() if part)
        return corrected

    def _fuzzy_fill(self, text: str, scores: np.ndarray) -> None:
        if not text:
            return
        hits = process.extract(
            text,
            self.fuzzy_names,
            scorer=fuzz.token_set_ratio,
            score_cutoff=FUZZY_CUTOFF,
            limit=10,
        )
        for _name, ratio, index in hits:
            if scores[index] <= 0:
                scores[index] = (ratio / 100.0) * NAME_WEIGHT

    def _rules(self, parsed: ParsedQuery, index: int) -> tuple[float, bool]:
        score = 0.0
        loose = False
        name = set(self.name_tokens[index])
        tokens = parsed.tokens
        token_set = set(tokens)
        if tokens:
            hits = sum(1 for token in token_set if token in name)
            score += 2.0 * (hits / len(token_set))
            if hits == len(token_set):
                score += 1.5
            brand_tokens = set(content_tokens(parsed.brand)) if parsed.brand else set()
            product_tokens = [token for token in token_set if token not in brand_tokens]
            missing = [token for token in product_tokens if token not in name]
            if missing:
                # A named brand should not drag in that brand's other products,
                # and a specific dal should not be padded with every other dal.
                score -= MISSING_PRODUCT_WORD * len(missing)
                loose = True

        if parsed.brand:
            if self.brands[index] == parsed.brand:
                score += BRAND_MATCH
            else:
                score -= BRAND_MISS
        elif self.brands[index] in OWN_BRANDS:
            score += OWN_BRAND_BOOST

        family = self.size_family[index]
        actual = self.size_value[index]
        if parsed.size_value and family == parsed.size_family and not math.isnan(actual):
            gap = abs(actual - parsed.size_value) / parsed.size_value
            if gap <= 0.05:
                score += SIZE_CLOSE
            elif gap <= 0.25:
                score += SIZE_NEAR

        if "milk" in token_set and not parsed.flavour_intent:
            category = self.categories[index]
            if "chocolate" in name or "biscuit" in name or category == "Bakery & Snacks":
                score -= MILK_UNRELATED_PENALTY
                loose = True
            elif ("powder" in name and "powder" not in token_set) or (
                "flavoured" in name and "flavoured" not in token_set
            ):
                score -= MILK_VARIANT_PENALTY
                loose = True
            elif (
                category == "Dairy & Eggs"
                and "milk" in name
                and "powder" not in name
                and "flavoured" not in name
            ):
                score += PLAIN_MILK

        if "atta" in token_set and not any(token.startswith("noodle") for token in token_set):
            if any(token.startswith("noodle") for token in name):
                score -= LOOSE_PENALTY
                loose = True

        rice_modifiers = {"flour", "bran", "cereal", "poha"}
        if "rice" in token_set and not (token_set & rice_modifiers):
            if (name & rice_modifiers) or "oil" in name:
                score -= LOOSE_PENALTY
                loose = True

        if "oil" in token_set and "hair" not in token_set and "face" not in token_set:
            if self.categories[index] != "Oils & Ghee":
                score -= LOOSE_PENALTY
                loose = True

        affinity = self.query_affinity.get(parsed.text, {}).get(self.skus[index], 0.0)
        popularity = self.popularity.get(self.skus[index], 0.0)
        score += min(1.2, 0.35 * math.log1p(affinity))
        score += min(0.3, 0.03 * math.log1p(popularity))
        return score, loose

    def _row(self, index: int, score: float) -> dict:
        price = float(self.prices[index])
        return {
            "sku_id": self.skus[index],
            "name": self.names[index],
            "brand": self.brands[index],
            "category": self.categories[index],
            "size": self.sizes[index],
            "price": None if math.isnan(price) else round(price, 2),
            "in_stock": bool(self.in_stock[index]),
            "availability": "In stock" if self.in_stock[index] else "Out of stock",
            "restock_eta": self.restock[index],
            "score": round(score, 4),
        }


def _clean_eta(value) -> str | None:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if text in {"", "nan", "NaT", "<NA>"}:
        return None
    return text


def _parsed_view(parsed: ParsedQuery) -> dict:
    return {
        "text": parsed.text,
        "tokens": list(parsed.tokens),
        "brand": parsed.brand,
        "min_price": parsed.min_price,
        "max_price": parsed.max_price,
        "size_value": parsed.size_value,
        "size_family": parsed.size_family,
        "cheap": parsed.cheap,
        "flavour_intent": parsed.flavour_intent,
        "blank": parsed.blank,
    }


_ENGINE: SearchEngine | None = None


def get_engine() -> SearchEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = SearchEngine()
    return _ENGINE


def search(query: str) -> list[str]:
    return get_engine().search(query)
