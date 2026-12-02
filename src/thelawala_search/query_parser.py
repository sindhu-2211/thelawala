"""Turn a customer query into tokens, a brand, a budget, and a pack size."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Longer phrases are applied first. Values are English catalog words.
PHRASES: tuple[tuple[str, str], ...] = (
    ("all purpose flour", "maida"),
    ("cottage cheese", "paneer"),
    ("red lentils", "masoor dal"),
    ("red lentil", "masoor dal"),
    ("kandi pappu", "toor dal"),
    ("kandipappu", "toor dal"),
    ("pesara pappu", "moong dal"),
    ("pesarapappu", "moong dal"),
    ("senaga pappu", "chana dal"),
    ("senagapappu", "chana dal"),
    ("minapa pappu", "urad dal"),
    ("biyyam pindi", "rice flour"),
    ("senaga pindi", "besan"),
    ("bangala dumpa", "potato"),
    ("gede paalu", "buffalo milk"),
    ("low fat milk", "toned milk"),
    ("refined oil", "sunflower oil"),
    ("sarson oil", "mustard oil"),
    ("idly rava", "idli rava"),
    ("kobbari kaya", "coconut"),
    ("dhaniya patta", "coriander leaves"),
    ("kadi patta", "curry leaves"),
    ("karivepaku", "curry leaves"),
    ("milk powder", "milk powder"),
    ("కంది పప్పు", "toor dal"),
    ("కంి పప్పు", "toor dal"),
    ("కది పప్పు", "toor dal"),
    ("కొబ్బరికాయ", "coconut"),
)

WORDS: dict[str, str] = {
    "paalu": "milk",
    "paal": "milk",
    "palu": "milk",
    "పాలు": "milk",
    "दूध": "milk",
    "doodh": "milk",
    "dudh": "milk",
    "perugu": "curd",
    "పెరుగు": "curd",
    "పెరుుగు": "curd",
    "dahi": "curd",
    "दही": "curd",
    "venna": "butter",
    "neyyi": "ghee",
    "nei": "ghee",
    "నెయ్యి": "ghee",
    "biyyam": "rice",
    "బియ్యం": "rice",
    "munagakaya": "drumstick",
    "munakkaya": "drumstick",
    "eggplant": "brinjal",
    "baingan": "brinjal",
    "vankaya": "brinjal",
    "ullipaya": "onion",
    "ఉల్లిపాయ": "onion",
    "ఉల్లిపాాయ": "onion",
    "ఉల్లిపపాయ": "onion",
    "pyaaz": "onion",
    "pyaz": "onion",
    "lehsun": "garlic",
    "lahsun": "garlic",
    "vellulli": "garlic",
    "bellam": "jaggery",
    "బెల్లం": "jaggery",
    "gur": "jaggery",
    "nimmakaya": "lemon",
    "నిమ్మకాయ": "lemon",
    "nimbu": "lemon",
    "pasupu": "turmeric",
    "పసుపు": "turmeric",
    "haldi": "turmeric",
    "gudlu": "eggs",
    "guddu": "eggs",
    "గుడ్లు": "eggs",
    "anda": "eggs",
    "majjiga": "buttermilk",
    "మజ్జిగ": "buttermilk",
    "మజజ్జిగ": "buttermilk",
    "chaas": "buttermilk",
    "allam": "ginger",
    "adrak": "ginger",
    "kheera": "cucumber",
    "keera": "cucumber",
    "tamata": "tomato",
    "టమాట": "tomato",
    "aloo": "potato",
    "dumpa": "potato",
    "sooji": "rava",
    "suji": "rava",
    "idly": "idli",
    "ravva": "rava",
    "pappu": "dal",
    "panner": "paneer",
    "choclate": "chocolate",
    "chocolaate": "chocolate",
    "choco": "chocolate",
    "pwdr": "powder",
    "seb": "apple",
    "kela": "banana",
    "kobbari": "coconut",
    "avakaya": "pickle",
    "ఆవకాయ": "pickle",
    "uppu": "salt",
    "chini": "sugar",
    "nune": "oil",
    "nuune": "oil",
    "atukulu": "poha",
    "flavored": "flavoured",
}

TOKEN_NORM = {"pwdr": "powder", "flavored": "flavoured"}

STOPWORDS = {"a", "an", "the", "and", "of", "for", "with", "in", "to", "by", "or"}

UNIT_TOKENS = {
    "kg", "kgs", "g", "gm", "gms", "gram", "grams", "ml", "l", "ltr",
    "litre", "liter", "litres", "liters", "pc", "pcs", "piece", "pieces", "nos", "pack",
}

BRAND_STOP = {"dairy", "mills", "mill", "farm", "foods", "food"}

FLAVOUR_WORDS = {
    "chocolate", "choclate", "chocolaate", "choco", "badam", "strawberry",
    "mango", "vanilla", "elaichi", "cardamom", "rose", "pista", "kesar",
    "saffron", "flavoured", "flavored", "sweet",
}

OWN_BRANDS = {"Thela Select", "Thela Fresh"}

_MAX_PRICE_RE = re.compile(
    r"\b(?:under|below|less than|upto|up to|max(?:imum)?|within)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_MIN_PRICE_RE = re.compile(
    r"\b(?:over|above|more than|min(?:imum)?|at least)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_CHEAP_RE = re.compile(r"\b(?:cheapest|cheap|lowest)\b", re.IGNORECASE)
_SIZE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kgs|kilograms|kilogram|kg|grams|gram|gms|gm|g|litres|liters|litre|liter|ltr|ml|l|pieces|piece|pcs|pc|nos)\b",
    re.IGNORECASE,
)
def tokenize(text: str) -> list[str]:
    """Keep letters, numbers, and vowel signs together.

    Hindi and Telugu words use combining marks. A plain ``\\w`` split would
    break दूध into two pieces and miss the alias.
    """
    text = unicodedata.normalize("NFC", "" if text is None else str(text).casefold())
    tokens: list[str] = []
    buffer: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in {"L", "M", "N"}:
            buffer.append(char)
        elif buffer:
            tokens.append("".join(buffer))
            buffer = []
    if buffer:
        tokens.append("".join(buffer))
    return tokens

_UNIT_FACTOR = {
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


@dataclass
class ParsedQuery:
    raw: str
    text: str
    tokens: list[str]
    brand: str | None
    min_price: float | None
    max_price: float | None
    size_value: float | None
    size_family: str | None
    cheap: bool
    flavour_intent: bool
    blank: bool


def content_tokens(text: str) -> list[str]:
    tokens = []
    for token in tokenize(text):
        if token.isdigit() or token[0].isdigit() or token in STOPWORDS or token in UNIT_TOKENS:
            continue
        tokens.append(TOKEN_NORM.get(token, token))
    return tokens


def _apply_phrases(text: str) -> str:
    for phrase, replacement in sorted(PHRASES, key=lambda item: len(item[0]), reverse=True):
        if phrase.isascii():
            text = re.sub(
                rf"(?<!\w){re.escape(phrase)}(?!\w)",
                replacement,
                text,
            )
        else:
            text = text.replace(phrase, replacement)
    return text


def apply_aliases(text: str) -> str:
    text = _apply_phrases(unicodedata.normalize("NFC", text.casefold().strip()))
    for word, replacement in sorted(WORDS.items(), key=lambda item: len(item[0]), reverse=True):
        if not word.isascii() and word in text:
            text = text.replace(word, f" {replacement} ")
    return " ".join(WORDS.get(token, token) for token in tokenize(text))


def _significant_brand_tokens(brand: str) -> list[str]:
    tokens = content_tokens(brand)
    significant = [token for token in tokens if token not in BRAND_STOP]
    return significant or tokens


def detect_brand(tokens: list[str], brands: list[str]) -> str | None:
    token_set = set(tokens)
    best: str | None = None
    best_len = 0
    best_full = 0
    for brand in brands:
        significant = _significant_brand_tokens(brand)
        if not significant or not all(token in token_set for token in significant):
            continue
        full = len(content_tokens(brand))
        if len(significant) > best_len or (len(significant) == best_len and full > best_full):
            best = brand
            best_len = len(significant)
            best_full = full
    return best


def parse_query(query: str, brands: list[str] | None = None) -> ParsedQuery:
    raw = "" if query is None else str(query)
    if not raw.strip():
        return ParsedQuery(raw, "", [], None, None, None, None, None, False, False, True)

    text = raw.casefold()
    max_price = None
    min_price = None
    max_match = _MAX_PRICE_RE.search(text)
    if max_match:
        max_price = float(max_match.group(1))
        text = _MAX_PRICE_RE.sub(" ", text)
    min_match = _MIN_PRICE_RE.search(text)
    if min_match:
        min_price = float(min_match.group(1))
        text = _MIN_PRICE_RE.sub(" ", text)

    cheap = _CHEAP_RE.search(text) is not None
    text = _CHEAP_RE.sub(" ", text)

    size_value = None
    size_family = None
    size_match = _SIZE_RE.search(text)
    if size_match:
        family, factor = _UNIT_FACTOR[size_match.group(2).lower()]
        size_value = float(size_match.group(1)) * factor
        size_family = family
        text = _SIZE_RE.sub(" ", text)

    text = apply_aliases(text)
    tokens = [token for token in text.split() if token not in STOPWORDS and token not in UNIT_TOKENS]
    brand = detect_brand(tokens, brands or [])
    flavour_intent = "milk" in tokens and any(token in FLAVOUR_WORDS for token in tokens)
    return ParsedQuery(
        raw=raw,
        text=" ".join(tokens),
        tokens=tokens,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        size_value=size_value,
        size_family=size_family,
        cheap=cheap,
        flavour_intent=flavour_intent,
        blank=not tokens,
    )
