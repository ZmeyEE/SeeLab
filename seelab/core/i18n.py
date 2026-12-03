"""UI language (Chinese / English).

Usage: every text shown to the user is written as T("Chinese source text") or T("Total {0}", n):
    Chinese mode: returned as is (str.format when there are arguments)
    English mode: the English for that Chinese sentence is looked up in the table EN; if missing, the Chinese is returned (so a forgotten translation only shows Chinese and never breaks anything)
The tables live in seelab/i18n/en_*.py and are loaded at start-up by load_translations(). tests/test_i18n.py checks that no string was forgotten.

Limitation (shortcut): T() looks up at call time. Module-level or class-level constants were looked up at import time and do not follow a language change;
wrap such strings in T() at the place where they are displayed (tools/i18n_wrap.py lists them).
Switching language rebuilds the whole main window (see switch_language in ui/main_window.py), so every text is drawn again in the new language.
"""
LANG = "zh"
EN: dict[str, str] = {}
SUPPORTED = ("zh", "en")


def set_lang(lang: str) -> None:
    global LANG
    LANG = lang if lang in SUPPORTED else "zh"


def get_lang() -> str:
    return LANG


def T(zh: str, *args, **kwargs) -> str:
    s = EN.get(zh, zh) if LANG == "en" else zh
    return s.format(*args, **kwargs) if (args or kwargs) else s


def register(table: dict[str, str]) -> None:
    EN.update(table)


def load_translations() -> None:
    """Import all English tables (idempotent). It is inside a function to avoid a circular import."""
    from .. import i18n  # noqa: F401
