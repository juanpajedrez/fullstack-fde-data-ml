"""In-memory access to the Ridgeline reference data in ``data/``.

``products.csv``, ``cross_reference.csv`` and ``customers.csv`` are small (a few hundred rows),
so they are loaded once with pandas and searched in Python. Every function here is pure
lookup logic; :mod:`fullstack_fde_data_ml.validation.tools` wraps them as LangChain tools.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import pandas as pd

from fullstack_fde_data_ml.config import DATA_DIR

RL_PATTERN = re.compile(r"\bRL\d{6}\b", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9#]+(?:[./-][a-z0-9]+)*")
_MIXED_FRACTION = re.compile(r"\d+-\d+/\d+")
_STOPWORDS = {"x", "ea", "each", "qty", "pcs", "pc", "of", "the", "for", "and", "a", "to", "with"}
_COMPANY_SUFFIXES = {"co", "company", "inc", "llc", "ltd", "corp", "corporation"}


@dataclass(frozen=True)
class Catalog:
    products: pd.DataFrame  # indexed by part_number
    cross_reference: pd.DataFrame
    customers: pd.DataFrame  # indexed by customer_id
    product_tokens: dict[str, set[str]]
    idf: dict[str, float]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False).apply(lambda s: s.str.strip())


@lru_cache(maxsize=4)
def load_catalog(data_dir: Path = DATA_DIR) -> Catalog:
    products = _read(data_dir / "products.csv")
    products["list_price"] = products["list_price"].astype(float)
    products = products.set_index("part_number", drop=False)
    xref = _read(data_dir / "cross_reference.csv")
    xref["key"] = xref["competitor_part_number"].map(normalize_part_number)
    customers = _read(data_dir / "customers.csv").set_index("customer_id", drop=False)

    product_tokens = {pn: tokenize(desc) for pn, desc in products["description"].items()}
    df = Counter(t for toks in product_tokens.values() for t in toks)
    n = len(product_tokens)
    idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
    return Catalog(products, xref, customers, product_tokens, idf)


# --------------------------------------------------------------------------- text helpers
def normalize_part_number(value: str) -> str:
    """Upper-case and drop spaces, so 'apx-vb-b55 ' and 'APX-VB-B55' compare equal."""
    return re.sub(r"\s+", "", str(value)).upper()


def tokenize(text: str) -> set[str]:
    """Lower-case search tokens; keeps sizes like 1/2-13 and 6204-2rs whole and also split."""
    text = str(text).lower().replace('"', " in ").replace("''", " in ")
    tokens: set[str] = set()
    for tok in _TOKEN.findall(text):
        if tok in _STOPWORDS:
            continue
        tokens.add(tok)
        if "-" in tok and not _MIXED_FRACTION.fullmatch(tok):  # keep 1-1/2 whole
            tokens.update(p for p in tok.split("-") if p and p not in _STOPWORDS)
        if tok.isalpha() and len(tok) > 3 and tok.endswith("s"):
            tokens.add(tok[:-1])  # bearings -> bearing
    return tokens


def _normalize_company(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", str(name).lower())
    return " ".join(w for w in words if w not in _COMPANY_SUFFIXES)


# --------------------------------------------------------------------------- products
def product_record(row: pd.Series) -> dict:
    return {
        "part_number": row["part_number"],
        "description": row["description"],
        "category": row["category"],
        "unit": row["unit"],
        "list_price": float(row["list_price"]),
        "status": row["status"],
        "replaced_by": row["replaced_by"] or None,
        "primary_warehouse": row["primary_warehouse"],
    }


def get_product(part_number: str, catalog: Catalog | None = None) -> dict | None:
    cat = catalog or load_catalog()
    key = normalize_part_number(part_number)
    if key not in cat.products.index:
        return None
    return product_record(cat.products.loc[key])


def resolve_replacement(part_number: str, catalog: Catalog | None = None) -> list[dict]:
    """Follow ``replaced_by`` links. Returns the chain, first item = ``part_number``."""
    chain: list[dict] = []
    seen: set[str] = set()
    current: str | None = part_number
    while current and current not in seen:
        seen.add(current)
        product = get_product(current, catalog)
        if product is None:
            break
        chain.append(product)
        current = product["replaced_by"] if product["status"] == "discontinued" else None
    return chain


def search_products(query: str, limit: int = 8, catalog: Catalog | None = None) -> list[dict]:
    """Rank products by IDF-weighted token overlap between ``query`` and their description."""
    cat = catalog or load_catalog()
    q = tokenize(query)
    if not q:
        return []
    scored = []
    for pn, toks in cat.product_tokens.items():
        common = q & toks
        if not common:
            continue
        score = sum(cat.idf.get(t, 0.0) for t in common)
        scored.append((score, pn))
    scored.sort(reverse=True)
    top = scored[:limit]
    best = top[0][0] if top else 1.0
    return [
        {**product_record(cat.products.loc[pn]), "score": round(s / best, 3)} for s, pn in top
    ]


def find_part_numbers(text: str) -> list[str]:
    """Ridgeline part numbers (RLxxxxxx) written in ``text``, in order, without repeats."""
    return list(dict.fromkeys(m.upper() for m in RL_PATTERN.findall(str(text))))


# --------------------------------------------------------------------------- cross reference
def cross_reference_rows(competitor_part_number: str, catalog: Catalog | None = None) -> list[dict]:
    cat = catalog or load_catalog()
    rows = cat.cross_reference[cat.cross_reference["key"] == normalize_part_number(competitor_part_number)]
    return [
        {
            "competitor": r["competitor"],
            "competitor_part_number": r["competitor_part_number"],
            "ridgeline_part_number": r["ridgeline_part_number"],
            "notes": r["notes"] or None,
            "last_verified": r["last_verified"] or None,
        }
        for _, r in rows.iterrows()
    ]


def find_competitor_numbers(text: str, catalog: Catalog | None = None) -> list[str]:
    """Competitor part numbers from the cross-reference sheet that appear in ``text``."""
    cat = catalog or load_catalog()
    haystack = str(text).upper()
    found = [
        cpn
        for cpn, key in zip(cat.cross_reference["competitor_part_number"], cat.cross_reference["key"])
        if key and re.search(rf"(?<![A-Z0-9]){re.escape(key)}(?![A-Z0-9])", haystack)
    ]
    return list(dict.fromkeys(found))


# --------------------------------------------------------------------------- customers
def find_customer(
    name_or_id: str, min_score: float = 0.75, catalog: Catalog | None = None
) -> dict | None:
    """Best customer for an id (C1003) or a company name, with a 0-1 match ``score``."""
    cat = catalog or load_catalog()
    value = str(name_or_id or "").strip()
    if not value:
        return None
    if value.upper() in cat.customers.index:
        return {**cat.customers.loc[value.upper()].to_dict(), "score": 1.0}

    target = _normalize_company(value)
    best, best_score = None, 0.0
    for _, row in cat.customers.iterrows():
        cand = _normalize_company(row["name"])
        score = SequenceMatcher(None, target, cand).ratio()
        if cand and (cand in target or target in cand):
            score = max(score, 0.9)
        if score > best_score:
            best, best_score = row, score
    if best is None or best_score < min_score:
        return None
    return {**best.to_dict(), "score": round(best_score, 3)}


def find_customer_in_text(text: str, catalog: Catalog | None = None) -> dict | None:
    """First customer whose (normalized) name appears in free text, e.g. an email signature."""
    cat = catalog or load_catalog()
    haystack = f" {_normalize_company(text)} "
    for _, row in cat.customers.iterrows():
        if f" {_normalize_company(row['name'])} " in haystack:
            return {**row.to_dict(), "score": 0.9}
    return None
