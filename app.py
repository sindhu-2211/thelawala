"""Thelawala search page."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st

from thelawala_search.data_loader import default_data_dir
from thelawala_search.engine import SearchEngine

st.set_page_config(page_title="Thelawala", page_icon="🛒", layout="centered")

EXAMPLES = [
    "milk",
    "paalu",
    "दूध",
    "godavari milk",
    "panner",
    "oil under 200",
    "atta 5kg",
    "cheap rice",
    "kandi pappu",
]


def _signature() -> tuple:
    folder = default_data_dir()
    signature = []
    for name in ("catalog.csv", "inventory.csv", "search_log.jsonl"):
        path = folder / name
        if path.exists():
            stat = path.stat()
            signature.append((name, stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


@st.cache_resource
def load_engine(signature: tuple) -> SearchEngine:
    """Build the index once, and again only when a source file changes."""
    return SearchEngine()


def _use_example(text: str) -> None:
    st.session_state["query"] = text


def _rupees(price) -> str:
    if price is None:
        return "—"
    if float(price).is_integer():
        return f"₹{int(price)}"
    return f"₹{price:.2f}"


def _when(eta: str | None) -> str:
    if not eta:
        return ""
    text = str(eta).strip()
    if "T" in text:
        return text.split("T", 1)[0]
    return text[:10]


def _understood(parsed: dict) -> str:
    parts = []
    if parsed.get("text"):
        parts.append(parsed["text"])
    if parsed.get("brand"):
        parts.append(parsed["brand"])
    if parsed.get("max_price") is not None:
        parts.append(f"at most {_rupees(parsed['max_price'])}")
    if parsed.get("min_price") is not None:
        parts.append(f"at least {_rupees(parsed['min_price'])}")
    if parsed.get("size_value") and parsed.get("size_family"):
        amount = parsed["size_value"]
        family = parsed["size_family"]
        if family == "weight":
            label = f"{amount / 1000:g} kg" if amount >= 1000 else f"{amount:g} g"
        elif family == "volume":
            label = f"{amount / 1000:g} L" if amount >= 1000 else f"{amount:g} ml"
        else:
            label = f"{amount:g} pcs"
        parts.append(label)
    if parsed.get("cheap"):
        parts.append("cheapest first")
    return " · ".join(parts)


def _styles() -> None:
    st.markdown(
        """
        <style>
          .block-container { padding-top: 2.2rem; max-width: 760px; }
          h1 { letter-spacing: -0.03em; margin-bottom: 0.15rem; }
          div[data-testid="stTextInput"] input {
            font-size: 1.05rem;
            padding: 0.7rem 0.8rem;
          }
          .product-name { font-size: 1.05rem; font-weight: 650; line-height: 1.3; }
          .product-meta { color: #5c675f; font-size: 0.92rem; margin-top: 0.15rem; }
          .price { font-size: 1.2rem; font-weight: 700; text-align: right; }
          .pill {
            display: inline-block;
            margin-top: 0.35rem;
            padding: 0.12rem 0.5rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 650;
          }
          .in { color: #146c43; background: #e5f6ec; }
          .out { color: #9a3412; background: #ffedd5; }
          .restock { color: #7c4a12; font-size: 0.85rem; margin-top: 0.25rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _card(rank: int, row: dict) -> None:
    eta = _when(row.get("restock_eta"))
    stock_class = "in" if row["in_stock"] else "out"
    restock = f'<div class="restock">Expected back {_escape(eta)}</div>' if eta and not row["in_stock"] else ""
    left, right = st.columns([5, 1])
    with left:
        st.markdown(
            f"""
            <div class="product-name">{rank}. {_escape(row["name"])}</div>
            <div class="product-meta">{_escape(row["brand"])} · {_escape(row["category"])} · {_escape(row["size"])}</div>
            <span class="pill {stock_class}">{_escape(row["availability"])}</span>
            {restock}
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(f'<div class="price">{_rupees(row["price"])}</div>', unsafe_allow_html=True)


def _escape(value) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def main() -> None:
    _styles()
    st.title("Thelawala")
    st.caption("Groceries in the words customers actually type. Prices are in rupees.")

    engine = load_engine(_signature())
    if "query" not in st.session_state:
        st.session_state["query"] = ""

    st.text_input(
        "Search",
        key="query",
        placeholder="Try milk, paalu, godavari milk, atta 5kg, oil under 200",
        label_visibility="collapsed",
    )
    st.caption("Examples")
    for start in (0, 5):
        columns = st.columns(5 if start == 0 else 4)
        for column, example in zip(columns, EXAMPLES[start:start + 5]):
            column.button(
                example,
                on_click=_use_example,
                args=(example,),
                use_container_width=True,
            )

    query = str(st.session_state["query"])
    if not query.strip():
        st.info("Search for a product, a brand, a pack size, or a budget.")
        return

    found = engine.search_detailed(query)
    understood = _understood(found["parsed"])
    st.markdown(
        f"**{len(found['results'])}** result{'s' if len(found['results']) != 1 else ''}"
        + (f" · {understood}" if understood else "")
        + f" · {found['elapsed_ms']:.0f} ms"
    )

    if not found["results"]:
        st.warning("Nothing in the catalog matches that. Try a product we sell, such as milk, rice, or atta.")
        return

    for rank, row in enumerate(found["results"], start=1):
        with st.container(border=True):
            _card(rank, row)


main()
