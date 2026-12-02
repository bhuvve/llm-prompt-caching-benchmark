"""The large fixed context every request sends: a parts catalog plus store policy.

It is generated deterministically (fixed seed), so it is byte-identical on every run.
That matters for prefix caching: one changed character starts a new cache prefix.
"""

import random

SYSTEM_PROMPT = (
    "You are the support assistant for Acme Industrial Parts. Answer ONLY from the "
    "catalog and policy documents provided. Be concise: at most 3 sentences or a short list. "
    "If the answer is not in the documents, say so."
)

_CATEGORIES = ["Hydraulics", "Electrical", "Pneumatics", "Fasteners", "Bearings", "Seals"]
_NOUNS = [
    "Valve",
    "Pump",
    "Relay",
    "Fitting",
    "Coupler",
    "Sensor",
    "Bracket",
    "Gasket",
    "Switch",
    "Cylinder",
    "Bushing",
    "Clamp",
    "Connector",
    "Filter",
    "Hose",
]
_ADJ = [
    "Heavy-Duty",
    "Compact",
    "High-Pressure",
    "Stainless",
    "Industrial",
    "Precision",
    "Low-Profile",
    "Reinforced",
    "Quick-Release",
    "Sealed",
]
_WAREHOUSES = ["Dallas-TX", "Reno-NV", "Columbus-OH", "Atlanta-GA"]


def build_catalog(n: int = 220) -> str:
    rng = random.Random(42)
    lines = ["SKU | Name | Category | Unit price USD | Stock | Warehouse"]
    for i in range(n):
        sku = f"AC-{1000 + i}"
        name = f"{rng.choice(_ADJ)} {rng.choice(_NOUNS)} {rng.randint(10, 99)}"
        cat = rng.choice(_CATEGORIES)
        price = rng.randint(400, 95000) / 100
        stock = rng.randint(0, 900)
        wh = rng.choice(_WAREHOUSES)
        lines.append(f"{sku} | {name} | {cat} | {price:.2f} | {stock} | {wh}")
    return "\n".join(lines)


POLICY = """\
RETURNS AND REFUNDS POLICY (effective 2026-01-01)
1. Unopened items may be returned within 30 days of delivery for a full refund.
2. Opened mechanical items (Hydraulics, Pneumatics, Fasteners, Bearings, Seals) may be
   returned within 30 days with a 10% restocking fee.
3. Opened electrical items may be returned within 14 days only if defective; non-defective
   opened electrical items are not returnable. Defective returns carry no restocking fee.
4. Custom-cut hoses and special orders are final sale.
5. Refunds are issued to the original payment method within 5 business days of inspection.

SHIPPING POLICY
- Orders over 250 USD ship free (ground). Orders under 250 USD pay a flat 14.95 USD.
- Same-day dispatch for orders placed before 2 PM local warehouse time.
- Expedited 2-day shipping costs 39 USD; overnight costs 79 USD.

WARRANTY
- All Precision and Stainless items carry a 2-year warranty; others carry 1 year.
- Warranty claims require the original order number and photos of the failed part.
"""

DOCUMENTS = (
    "PARTS CATALOG\n" + build_catalog(),
    POLICY,
)


def static_text() -> str:
    """System prompt plus documents: the part that must stay byte-identical across calls."""
    return SYSTEM_PROMPT + "\n\n" + "\n\n".join(DOCUMENTS)


QUESTIONS = (
    "What is the unit price and stock level of SKU AC-1007?",
    "Which warehouse holds the most units of 'Hydraulics' category parts? Give the total.",
    "List the three most expensive items in the 'Electrical' category with their prices.",
    "What is the return policy for opened electrical items, and what restocking fee applies?",
)
