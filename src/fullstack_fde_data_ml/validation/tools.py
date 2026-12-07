"""LangChain tools over the Ridgeline catalog, for the validation LLM (and for notebooks).

Each tool returns plain JSON-able data. The deterministic part of the validation node calls
the same functions from :mod:`fullstack_fde_data_ml.validation.catalog` directly.
"""

from langchain_core.tools import tool

from fullstack_fde_data_ml.validation import catalog


@tool
def lookup_product(part_number: str) -> dict:
    """Look up a Ridgeline part number (RLxxxxxx) in products.csv.

    Returns the product (description, unit, price, status) and, when it is discontinued,
    the replacement chain. `found` is false when Ridgeline has no such part number.

    Args:
        part_number: Ridgeline part number, e.g. "RL171482".
    """
    chain = catalog.resolve_replacement(part_number)
    if not chain:
        return {"found": False, "part_number": part_number}
    return {"found": True, "product": chain[0], "replacement_chain": chain[1:]}


@tool
def lookup_cross_reference(competitor_part_number: str) -> dict:
    """Map a competitor part number (e.g. Apex "APX-VB-B55", Northfield "NF-220418") to
    Ridgeline part numbers using cross_reference.csv. The sheet is incomplete: no match does
    not mean Ridgeline lacks the item. Read `notes` (e.g. "close sub", "pkg qty differs").

    Args:
        competitor_part_number: The competitor's part number as written.
    """
    rows = catalog.cross_reference_rows(competitor_part_number)
    for row in rows:
        row["product"] = catalog.get_product(row["ridgeline_part_number"])
    return {"found": bool(rows), "matches": rows}


@tool
def search_products(query: str, limit: int = 8) -> list[dict]:
    """Search products.csv by description. Use specific words: type, size, grade, material,
    standard (e.g. "ball valve 1/2 brass full port", "hydraulic return filter 10 micron").
    Results are ranked by keyword overlap (`score` 1.0 = best in this result), so check that
    every spec of the request really matches before choosing one.

    Args:
        query: Free-text description of the item.
        limit: Maximum number of results (default 8).
    """
    return catalog.search_products(query, limit=limit)


@tool
def lookup_customer(name_or_id: str) -> dict:
    """Find a Ridgeline customer in customers.csv by id (e.g. "C1003") or company name
    (fuzzy match). Returns customer_id, name, region and pricing_tier when found.

    Args:
        name_or_id: Customer id or company name as written in the RFQ.
    """
    customer = catalog.find_customer(name_or_id)
    return {"found": customer is not None, "customer": customer}


VALIDATION_TOOLS = [lookup_product, lookup_cross_reference, search_products, lookup_customer]
