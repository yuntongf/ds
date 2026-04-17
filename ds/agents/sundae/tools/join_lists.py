"""``join_lists`` — set operations over arbitrary lists.

Most useful for triangulating: given "countries ≥20% foreign-born"
and "countries with criminality Δ ≥ +0.2", return the intersection.
String matching is case-sensitive by default; set ``case_insensitive``
for fuzzy equality.
"""

from __future__ import annotations

import json


from ds.agents.sundae.core.tool import tool


_OPS = {"intersection", "union", "difference", "symmetric_difference"}


@tool(
    "Set operations over two or more lists: intersection, union, "
    "difference, symmetric_difference. Use this to triangulate (e.g., "
    "intersect two candidate lists) instead of doing it mentally."
)
def join_lists(
    op: str,
    lists: list,
    case_insensitive: bool = False,
) -> str:
    """op: One of intersection | union | difference | symmetric_difference
    lists: Two or more lists of strings (the caller passes an array of arrays)
    case_insensitive: Match case-insensitively (default false)
    """
    if op not in _OPS:
        return f"Error: unknown op '{op}'. Options: {sorted(_OPS)}"
    if not lists or not isinstance(lists, list) or not all(isinstance(x, list) for x in lists):
        return "Error: 'lists' must be an array of arrays."
    if len(lists) < 2:
        return "Error: need at least two lists."

    def norm(x: object) -> str:
        s = str(x)
        return s.lower().strip() if case_insensitive else s.strip()

    # Preserve first-seen display form per normalized key across all lists.
    display: dict[str, str] = {}
    sets: list[set[str]] = []
    for sublist in lists:
        s = set()
        for item in sublist:
            k = norm(item)
            if not k:
                continue
            display.setdefault(k, str(item))
            s.add(k)
        sets.append(s)

    if op == "intersection":
        result = set.intersection(*sets)
    elif op == "union":
        result = set.union(*sets)
    elif op == "difference":
        result = sets[0].difference(*sets[1:])
    else:  # symmetric_difference
        result = sets[0]
        for s in sets[1:]:
            result = result.symmetric_difference(s)

    items = sorted(display[k] for k in result)
    return json.dumps(
        {"op": op, "input_sizes": [len(s) for s in sets], "result_size": len(items), "items": items},
        indent=1,
    )
