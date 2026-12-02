# Thelawala Grocery Search

This is my solution for the Two Theta take-home assignment. It is a local search engine for a grocery catalog. A customer types a short query, and it returns at most 10 catalog SKUs, best match first.

The search log that came with the assignment had 2,782 failed searches out of 6,578. Looking through them, people were searching in English, Telugu, and Hindi, with typos, brand names, budgets, and pack sizes. So the engine had to understand queries like `paalu`, `kandi pappu`, `godavari milk`, `oil under 200`, and `atta 5kg`. Everything runs on the files in `data/`. There is no external search API and no LLM call when a customer searches.

## What I built

- `src/thelawala_search/engine.py` — the search engine. It builds a field-weighted BM25 index over the catalog and applies the business rules.
- `src/thelawala_search/query_parser.py` — turns the query into tokens, a brand, a budget, and a pack size.
- `src/thelawala_search/data_loader.py` — loads and cleans the catalog and inventory.
- `src/thelawala_search/log_signals.py` — pulls trusted signals out of the old search log.
- `src/thelawala_search/batch.py` — runs many queries from a file and writes JSONL.
- `app.py` — a small Streamlit search page.
- `tests/` — 14 automated tests, plus my hand-labelled judgements.

## What was wrong with the data

Before writing any code I went through the three files myself, and there were a few real problems.

**Prices were in two different units.** All 150 `metro_feed` prices are in paise, so `7800` for Gomatha full cream milk is actually Rs 78. The other two suppliers are in rupees, except four apple rows stored as `22264` and `23068`. I divide anything at 10,000 or above on a non-metro row by 100. The 25 kg Kisanpur rice bag at 1,563 stays as it is, because that is a real rupee price. There is a test for all three cases.

**82 products are discontinued.** I remove them before indexing, so they never show up in results.

**41 catalog products have no inventory row at all**, including a real one, Thela Select paneer `TW50677`. I keep those searchable but marked out of stock, since hiding the only matching paneer would be worse than showing it as unavailable. Nine inventory rows have no catalog product and are ignored.

**42 product names repeat at a different pack size.** I keep them as separate SKUs, which is what makes `atta 5kg` able to prefer the 5 kg bag.

**Descriptions are empty on hundreds of rows**, so a description match is a weak signal. The product name carries weight 3, the brand 2, the category 1, and the description 1.

**The search log is only partly useful.** I only count clicks and add-to-cart events that came from the search results page and were not sponsored. Browse events are ignored because they often follow a failed search. Add-to-cart counts three times a click. The boost is small, so a popular SKU can't replace a better text match.

## How a search runs

The index is built once when the engine starts. A search never rereads the CSVs.

1. The parser lowercases the query and pulls out the budget (`under 200`, `over 50`), the pack size, and words like `cheap`.
2. A fixed alias list maps local words to catalog words. `paalu`, `పాలు`, and `दूध` all become milk. `kandi pappu` and `కంది పప్పు` become toor dal. The list covers the common failed searches from the log, like `munagakaya`, `eggplant`, and `red lentils`.
3. A word that isn't in the catalog vocabulary gets spell-corrected with RapidFuzz at a cutoff of 82, but only if the length is close. `panner` is in the alias list too, so it becomes paneer before scoring.
4. BM25 scores four fields and adds them up: name × 3, brand × 2, category × 1, description × 1. A search for milk should hit the product name, not a passing mention in some description.
5. If BM25 finds nothing at all, a fuzzy match against product names is the fallback. It never runs when BM25 already found something.
6. The business rules adjust the score. Wrong-type products (milk powder for `milk`, noodles for `atta`) are held back while something better exists.
7. In-stock products come first. Within that, the higher score wins. `cheap` sorts by price. For a query with no brand, at most 5 of the 10 results come from one brand, so `milk` doesn't return one supplier's whole shelf.

A blank query, `fish`, `phone recharge`, and `xyz123random` all return `[]`.

## The business decisions

**Brand vs private label.** If the customer names a brand, that brand wins. A Godavari match gets +4.5 and other brands get −2.0 on `godavari milk`. Thela Select and Thela Fresh get a small +0.45 only when no brand was named. I put customer intent ahead of the promotion goal, because a customer who typed "godavari" will just not buy Thela Select milk if we show that instead.

**Stock.** In-stock always ranks above out-of-stock. Out-of-stock products still appear, with the restock date when the file has one. Discontinued ones never appear.

**Budget.** `oil under 200` is a hard filter. Nothing above Rs 200 comes back, no matter how good the text match is. A minimum works the same way. If nothing is in the range, the result is empty.

**Pack size.** Sizes are converted to grams, ml, or pieces. A gap of up to 5% adds 2.2 to the score, up to 25% adds 0.8. For `atta 5kg` the 5 kg bags come first and the 1 kg and 10 kg ones can follow. There is no hard requirement on the exact size.

**Plain milk.** Unless the query asks for a flavour (`MILK CHOCOLAATE`), drinking milk in Dairy & Eggs gets a boost. Chocolate, biscuits, and bakery items get pushed down. Milk powder and flavoured milk are held back while plain milk exists. I did the same for atta vs atta noodles and for cooking oil vs hair oil.

**Cheapest.** `cheap rice` sorts matching rice by price, lowest first. Rice flour is not treated as rice.

**History.** Only organic search clicks and add-to-carts count. The boost supports the text score and cannot replace it.

## How to run it

Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the tests:

```powershell
python -m pytest tests -q
```

Run the search page:

```powershell
streamlit run app.py
```

`app.py` and `pytest.ini` handle the import path themselves. If you want `python -m thelawala_search.batch` without setting anything, `pip install -e .` also works.

## Batch search

One query per line in, one JSON object per line out, in the same order, original text kept (blank lines included). Each line has at most 10 real catalog SKUs, best first. An unknown query gets `"results": []`.

```powershell
$env:PYTHONPATH = "src"
python -m thelawala_search.batch queries.txt results.jsonl
```

or, without setting anything:

```powershell
python src\thelawala_search\batch.py queries.txt results.jsonl
```

The `results.jsonl` in this folder is the run of `queries.txt` through the current engine.

## Tests and search quality

14 tests pass: blank query, at most 10 real SKUs, local-language words, typos, brand, budget, pack size, cheapest, brand mix on generic queries, single brand on branded queries, unknown queries, in-stock before out-of-stock, no discontinued SKUs, rupee prices, missing stock, the batch file, and a 20,000-row timing check.

`tests/judgements.json` is a set of 16 queries I labelled by hand. Grade 3 is the best fit (plain milk, the named brand, a 5 kg atta bag), grade 2 is the right type, grade 1 is related but not what was asked. On those queries the engine gets:

| Metric | Value |
| --- | --- |
| Precision@10 | 1.00 |
| Recall@10 | 0.65 |
| NDCG@10 | 0.98 |

Every single query had precision of 1.00. Recall is low only because milk alone has 31 relevant products and the engine returns 10 — that is the cap in the brief, not wrong results inside the list. These numbers come from my own labelling, so they are only as good as that labelling. That is the honest way to read them.

## Scale

The catalog is about 1,100 products today and might grow to 20,000. The real catalog (1,020 sellable rows after dropping discontinued) indexes in about 1.6 seconds. A 20,000-row copy of it indexes in about 2 seconds, peak memory was around 17 MB, and the median search was about 15 ms with the slowest around 31 ms. The 20,000-row test in the suite checks that.

The 20,000-row copy repeats the current catalog, so it doesn't test a bigger vocabulary. I would re-run the timing on a real 20,000-product catalog before calling it production ready.

## What is still weak

- The local-language coverage is a hand-made list. A new Telugu spelling misses until someone adds it.
- Typo correction is edit distance against known words. A long garbled phrase won't get fixed.
- The fuzzy fallback only runs when BM25 finds nothing. A query that half-matches the wrong products doesn't get a second fuzzy pass.
- No personalization. Every customer sees the same order.

## AI usage

I built this with an AI coding assistant, like pair programming. The decisions, the data findings, and the relevance labels are mine; the first drafts of most of the Python came from the assistant, and I reviewed and tested all of it. The details are in `AI_USAGE.md`.
