"""Node catalog and search.

Purpose: with many nodes the toolbox must support browsing by category and searching by keyword. This file only handles data and has no Qt dependency, so the search rules can be tested on their own.

Search rule: the query is split on whitespace and every word must appear in one of the node's name, id, category, description, keywords or port names (case-insensitive);
nodes whose name matches are ranked first. For example "canny", "edge", "yolo detect" and "qr" all find the matching nodes.
"""
import importlib.util

from .i18n import T
from .names_en import CATEGORIES_EN
from .node import NODE_TYPES, Node, TYPE_LABEL

CATEGORY_ORDER = ["來源", "色彩", "濾波", "形態學", "門檻", "邊緣", "幾何", "輪廓與形狀", "特徵",
                  "偵測", "運動", "深度學習", "運算", "繪製與輸出", "自訂模塊", "其他"]


def ensure_category(name: str) -> None:
    """A custom module may use a new category name: insert it before "Other" so the toolbox can order it."""
    if name not in CATEGORY_ORDER:
        CATEGORY_ORDER.insert(len(CATEGORY_ORDER) - 1, name)


def haystack(cls: type[Node]) -> str:
    ports = " ".join(f"{n} {TYPE_LABEL.get(t, t)}" for n, t in (*cls.INPUTS, *cls.OUTPUTS))
    ports_en = " ".join(f"{n} {t}" for n, t in (*cls.INPUTS, *cls.OUTPUTS))          # English type names of the ports: boxes, image, points...
    return " ".join((cls.TITLE, cls.TITLE_EN, cls.TYPE, cls.CATEGORY, CATEGORIES_EN.get(cls.CATEGORY, ""),
                     cls.DESC, T(cls.DESC), *cls.KEYWORDS, ports, ports_en)).lower()


def search(query: str = "") -> list[type[Node]]:
    """Return the matching node classes, ordered by name match, category order, then name. An empty string returns everything."""
    tokens = query.lower().split()
    hits = [c for c in NODE_TYPES.values() if all(t in haystack(c) for t in tokens)]

    def rank(c):
        in_title = all(t in (c.TITLE + c.TITLE_EN + c.TYPE).lower() for t in tokens) if tokens else True
        cat = CATEGORY_ORDER.index(c.CATEGORY) if c.CATEGORY in CATEGORY_ORDER else len(CATEGORY_ORDER)
        return (not in_title, cat, c.TITLE)
    return sorted(hits, key=rank)


def grouped(classes: list[type[Node]]) -> dict[str, list[type[Node]]]:
    """Group by category, in CATEGORY_ORDER order."""
    out: dict[str, list[type[Node]]] = {}
    for c in sorted(classes, key=lambda c: (CATEGORY_ORDER.index(c.CATEGORY) if c.CATEGORY in CATEGORY_ORDER else 99, c.TITLE)):
        out.setdefault(c.CATEGORY, []).append(c)
    return out


def missing_requirements(cls: type[Node]) -> list[str]:
    """Packages a node needs that cannot be found in the current environment (only checks that they exist without importing them, so it is fast)."""
    return [m for m in cls.REQUIRES if importlib.util.find_spec(m) is None]
