"""English translation tables. Each en_*.py provides a TABLE dict (key is the Chinese source text, value is the English) that is registered with core/i18n on import."""
from ..core.i18n import register
from . import en_catalog, en_nodes, en_ui

for _m in (en_ui, en_nodes, en_catalog):
    register(_m.TABLE)
