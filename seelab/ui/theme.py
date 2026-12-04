"""Look of the whole program: color tokens for a light and a dark theme, text size, the Qt palette, the style sheet, and a few generated images.

How it is organized
    LIGHT / DARK       the color tokens (one dict per theme, written in HSL); every color in the UI comes from here
    SIZES              the text sizes the user can choose (View > Text size); BASE_PT is the current one, SCALE = BASE_PT / 12 scales fixed geometry too
    apply(app, mode, size)  "system" follows the Windows color mode, "light" and "dark" force one; builds the palette and the style sheet and refreshes the
                       module-level names below (BG, SURFACE, ACCENT, TEXT ...) so painting code that reads theme.TEXT at paint time gets the current colors
    tokens() / name()  the current token dict and "light" / "dark"
Why both a palette and a style sheet: the style sheet colors the widgets we care about, the palette colors everything else (list rows, tab pages, check boxes in
dialogs). With only the style sheet, Windows dark mode left unstyled widgets dark while our text stayed dark (seen on a second computer: unreadable panels).
Switching the theme or the text size while the program runs rebuilds the main window (like the language switch), because some widgets copy colors and sizes
when they are created. Arrow and check-mark images used by the style sheet are drawn into the data folder (small PNGs, regenerated per theme).
"""
import os


def hsl(h: float, s: float, l: float) -> str:
    """Hex color from hue (degrees), saturation and lightness (percent). The palette below is written in HSL on purpose: saturation and lightness are the two
    numbers that decide how tiring a color is, and writing them out makes the choices visible and testable."""
    import colorsys
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360, l / 100, s / 100)
    return "#{:02X}{:02X}{:02X}".format(round(r * 255), round(g * 255), round(b * 255))


# Color tokens, designed for tired eyes and for people who find black-and-blue schemes ugly (tests/test_theme.py checks these rules):
#   * large areas (backgrounds, cards, the canvas) are warm neutrals: hue 30-40 degrees, saturation 5-22 %, never pure white or pure black, so no glare and no blue cast;
#     the dark theme is a warm charcoal, not a black-blue one;
#   * text is soft, not pure: dark warm gray on light, soft cream-gray on dark; still far above the WCAG contrast needed to read (7:1 and more) but not harsh;
#   * the accent (a calm sage teal) and the status colors carry the saturation, in small areas only, and are toned down (light theme about 50 %, dark theme about 30 %);
#     saturated colors on a dark background vibrate, so the dark theme uses lighter and calmer versions of the same hues;
#   * the data-type colors have about the same lightness inside a theme so none of them shouts, and still differ in hue so they can be told apart.
LIGHT = dict(
    bg=hsl(38, 14, 94), surface=hsl(40, 22, 98), surface2=hsl(38, 16, 96), border=hsl(36, 12, 88), border_strong=hsl(36, 10, 78),
    text=hsl(30, 14, 18), muted=hsl(30, 7, 38),
    accent=hsl(168, 48, 26), accent_hover=hsl(168, 48, 21), accent_soft=hsl(165, 30, 89), on_accent=hsl(40, 25, 97),
    pink=hsl(350, 42, 50), danger=hsl(4, 50, 44), ok=hsl(142, 38, 32), warn=hsl(34, 72, 34),
    canvas=hsl(40, 16, 96), dot=hsl(36, 10, 84), node=hsl(40, 22, 98), node_border=hsl(36, 11, 84), preview=hsl(30, 6, 9),
    t_image=hsl(172, 48, 38), t_boxes=hsl(28, 62, 48), t_points=hsl(280, 32, 56), t_contours=hsl(112, 34, 40),
    t_lines=hsl(340, 42, 56), t_value=hsl(30, 6, 52), t_any=hsl(30, 8, 40),
)
DARK = dict(
    bg=hsl(30, 6, 10), surface=hsl(30, 6, 13.5), surface2=hsl(30, 6, 17), border=hsl(30, 5, 21), border_strong=hsl(30, 5, 29),
    text=hsl(38, 14, 84), muted=hsl(34, 7, 62),
    accent=hsl(165, 30, 60), accent_hover=hsl(165, 34, 66), accent_soft=hsl(165, 18, 20), on_accent=hsl(165, 25, 9),
    pink=hsl(350, 45, 70), danger=hsl(4, 52, 66), ok=hsl(142, 34, 60), warn=hsl(38, 58, 60),
    canvas=hsl(30, 6, 11.5), dot=hsl(30, 5, 19), node=hsl(30, 6, 17.5), node_border=hsl(30, 5, 27), preview=hsl(30, 6, 7),
    t_image=hsl(170, 32, 60), t_boxes=hsl(32, 56, 62), t_points=hsl(280, 30, 72), t_contours=hsl(112, 30, 60),
    t_lines=hsl(340, 44, 70), t_value=hsl(30, 6, 58), t_any=hsl(34, 10, 74),
)
# Hue of each node category (the strip at the top of a node); the same moderate saturation for all, so no category shouts
CATEGORY_HUE = {"來源": 168, "色彩": 32, "濾波": 130, "形態學": 270, "門檻": 335, "邊緣": 190, "幾何": 215, "輪廓與形狀": 48,
                "特徵": 350, "偵測": 12, "運動": 150, "深度學習": 255, "運算": 30, "繪製與輸出": 220}

# Text sizes in points; "normal" is larger than a typical Windows program because older teachers found the first version too small
SIZES = {"small": 10.5, "normal": 12.0, "large": 14.0, "xlarge": 16.0}
DEFAULT_SIZE = "normal"

_current = "light"
_size = DEFAULT_SIZE
BASE_PT = SIZES[DEFAULT_SIZE]
SCALE = 1.0
# Module-level names read by painting code (theme.TEXT, theme.ACCENT ...); apply() refreshes them. Old names (PINK, MINT, CREAM, CYAN, GREEN, WHITE) are kept
# so older code keeps working: PINK = selection color, MINT = border, CREAM = card / node background, CYAN = accent, GREEN = ok, WHITE = surface.
BG = SURFACE = SURFACE2 = BORDER = BORDER_STRONG = TEXT = MUTED = ACCENT = ACCENT_HOVER = ACCENT_SOFT = ON_ACCENT = ""
PINK = DANGER = ERROR = OK = WARN = CANVAS = DOT = NODE = NODE_BORDER = PREVIEW = ""
MINT = CREAM = CYAN = GREEN = WHITE = ""


def category_tint(category: str) -> str:
    h = CATEGORY_HUE.get(category)
    if h is None:
        return tokens()["accent"]
    return hsl(h, 42, 60) if _current == "light" else hsl(h, 36, 62)


def tokens() -> dict:
    return LIGHT if _current == "light" else DARK


def name() -> str:
    return _current


def size_name() -> str:
    return _size


def px(n: float) -> int:
    """A length in pixels scaled with the text size (paddings, margins), so bigger text keeps its breathing room."""
    return max(1, round(n * SCALE))


def type_color(port_type: str) -> str:
    """Color of a data type (ports and edges)."""
    t = tokens()
    return t.get("t_" + port_type, t["t_any"])


def _set(theme_name: str, size: str = DEFAULT_SIZE) -> None:
    global _current, _size, BASE_PT, SCALE, BG, SURFACE, SURFACE2, BORDER, BORDER_STRONG, TEXT, MUTED, ACCENT, ACCENT_HOVER, ACCENT_SOFT, ON_ACCENT
    global PINK, DANGER, ERROR, OK, WARN, CANVAS, DOT, NODE, NODE_BORDER, PREVIEW, MINT, CREAM, CYAN, GREEN, WHITE
    _current = theme_name
    _size = size if size in SIZES else DEFAULT_SIZE
    BASE_PT = SIZES[_size]
    SCALE = BASE_PT / SIZES[DEFAULT_SIZE]
    t = tokens()
    BG, SURFACE, SURFACE2, BORDER, BORDER_STRONG = t["bg"], t["surface"], t["surface2"], t["border"], t["border_strong"]
    TEXT, MUTED = t["text"], t["muted"]
    ACCENT, ACCENT_HOVER, ACCENT_SOFT, ON_ACCENT = t["accent"], t["accent_hover"], t["accent_soft"], t["on_accent"]
    PINK, DANGER, OK, WARN = t["pink"], t["danger"], t["ok"], t["warn"]
    ERROR = DANGER
    CANVAS, DOT, NODE, NODE_BORDER, PREVIEW = t["canvas"], t["dot"], t["node"], t["node_border"], t["preview"]
    MINT, CREAM, CYAN, GREEN, WHITE = NODE_BORDER, NODE, ACCENT, OK, SURFACE


_set("light")                                  # importable and usable before apply() is called (tests, tools)


def palette(theme_name: str | None = None):
    """The Qt palette of a theme: every role is set, so no widget falls back to the system's (possibly dark) colors."""
    from PyQt6.QtGui import QColor, QPalette
    t = LIGHT if (theme_name or _current) == "light" else DARK
    P = QPalette.ColorRole
    pal = QPalette()
    roles = {
        P.Window: t["bg"], P.WindowText: t["text"], P.Base: t["surface"], P.AlternateBase: t["surface2"], P.Text: t["text"],
        P.Button: t["surface"], P.ButtonText: t["text"], P.BrightText: t["text"], P.ToolTipBase: t["surface"], P.ToolTipText: t["text"],
        P.PlaceholderText: t["muted"], P.Highlight: t["accent"], P.HighlightedText: t["on_accent"], P.Link: t["accent"], P.LinkVisited: t["pink"],
        P.Light: t["surface"], P.Midlight: t["surface2"], P.Mid: t["border"], P.Dark: t["border_strong"], P.Shadow: t["preview"],
    }
    for role, color in roles.items():
        pal.setColor(role, QColor(color))
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(t["muted"]))
    return pal


def font_families() -> list[str]:
    """Fonts in order of preference: the Windows 11 UI font, then the classic one, then a Traditional Chinese UI font for the glyphs the first two lack."""
    return ["Segoe UI Variable Text", "Segoe UI", "Microsoft JhengHei UI", "Microsoft JhengHei"]


def qfont(rel: float = 1.0, bold: bool = False):
    """A font whose size is `rel` times the current text size (1.0 = the base size the user chose)."""
    from PyQt6.QtGui import QFont
    f = QFont()
    f.setFamilies(font_families())
    f.setPointSizeF(BASE_PT * rel)
    f.setBold(bold)
    return f


def _asset_dir() -> str:
    from ..core import appdata
    return appdata.sub("ui-cache", _current, create=True)


def _asset(name: str) -> str:
    """Path (forward slashes, as the style sheet wants) of a generated image; it is drawn on first use and when missing."""
    path = os.path.join(_asset_dir(), name + ".png")
    if not os.path.isfile(path):
        from .icons import draw_asset
        draw_asset(name, path, tokens())
    return path.replace("\\", "/")


def stylesheet() -> str:
    t = tokens()
    chev_down, chev_up, chev_right, check = _asset("chevron-down"), _asset("chevron-up"), _asset("chevron-right"), _asset("check")
    arrow = px(11)
    ind = px(18)
    small = round(BASE_PT * 0.88 * 10) / 10
    return f"""
    QMainWindow, QDialog {{ background-color: {t['bg']}; }}
    QToolTip {{ background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border_strong']}; border-radius: 6px; padding: {px(5)}px {px(9)}px; }}
    QLabel {{ background: transparent; }}
    QCheckBox, QRadioButton {{ spacing: {px(9)}px; background: transparent; }}
    QCheckBox:disabled {{ color: {t['muted']}; }}

    QMenuBar {{ background-color: {t['bg']}; padding: {px(3)}px {px(6)}px; }}
    QMenuBar::item {{ padding: {px(7)}px {px(13)}px; border-radius: 6px; background: transparent; }}
    QMenuBar::item:selected {{ background-color: {t['surface2']}; }}
    QMenu {{ background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: 10px; padding: {px(6)}px; }}
    QMenu::item {{ padding: {px(8)}px {px(30)}px {px(8)}px {px(16)}px; border-radius: 6px; }}
    QMenu::item:selected {{ background-color: {t['accent_soft']}; color: {t['text']}; }}
    QMenu::item:disabled {{ color: {t['muted']}; }}
    QMenu::separator {{ height: 1px; background: {t['border']}; margin: {px(6)}px {px(8)}px; }}

    QGroupBox {{
        background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: 12px;
        margin-top: {px(28)}px; padding: {px(12)}px {px(8)}px {px(8)}px {px(8)}px; font-weight: 600;
    }}
    QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 6px; top: 0px; padding: 0 4px; color: {t['muted']}; }}

    QPushButton {{
        background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border_strong']}; border-radius: 9px;
        padding: {px(9)}px {px(16)}px; font-weight: 600;
    }}
    QPushButton:hover {{ background-color: {t['surface2']}; border-color: {t['accent']}; }}
    QPushButton:pressed {{ background-color: {t['accent_soft']}; }}
    QPushButton:checked {{ background-color: {t['accent_soft']}; border-color: {t['accent']}; color: {t['text']}; }}
    QPushButton:disabled {{ background-color: {t['bg']}; color: {t['muted']}; border-color: {t['border']}; }}
    QPushButton#primary {{ background-color: {t['accent']}; color: {t['on_accent']}; border-color: {t['accent']}; }}
    QPushButton#primary:hover {{ background-color: {t['accent_hover']}; border-color: {t['accent_hover']}; }}
    QPushButton#primary:disabled {{ background-color: {t['border']}; color: {t['muted']}; border-color: {t['border']}; }}
    QPushButton#compact {{ padding: {px(5)}px {px(12)}px; border-radius: {px(8)}px; }}

    QToolButton {{
        background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border_strong']}; border-radius: {px(8)}px;
        padding: {px(5)}px {px(10)}px; font-weight: 600;
    }}
    QToolButton:hover {{ background-color: {t['surface2']}; border-color: {t['accent']}; }}
    QToolButton:pressed {{ background-color: {t['accent_soft']}; }}
    QToolButton:checked {{ background-color: {t['accent_soft']}; border-color: {t['accent']}; }}
    QToolButton:disabled {{ background-color: {t['bg']}; color: {t['muted']}; border-color: {t['border']}; }}

    QSlider::groove:horizontal {{ height: {px(4)}px; background: {t['border_strong']}; border-radius: {px(2)}px; }}
    QSlider::sub-page:horizontal {{ background: {t['accent']}; border-radius: {px(2)}px; }}
    QSlider::handle:horizontal {{ width: {px(14)}px; height: {px(14)}px; margin: -{px(5)}px 0; border-radius: {px(7)}px;
        background: {t['surface']}; border: 2px solid {t['accent']}; }}
    QSlider::handle:horizontal:hover {{ background: {t['accent_soft']}; }}

    QPushButton#lang {{ border-radius: {px(14)}px; padding: {px(4)}px {px(16)}px; font-size: {small}pt; background-color: {t['surface']}; }}
    QPushButton#lang:checked {{ background-color: {t['accent']}; color: {t['on_accent']}; border-color: {t['accent']}; }}

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
        background-color: {t['surface']}; border: 1px solid {t['border_strong']}; border-radius: 9px; padding: {px(6)}px {px(9)}px; min-height: {px(22)}px;
        selection-background-color: {t['accent']}; selection-color: {t['on_accent']};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border: 1px solid {t['accent']}; }}
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ background-color: {t['bg']}; color: {t['muted']}; border-color: {t['border']}; }}
    QLineEdit:read-only {{ background-color: {t['surface2']}; }}
    QPlainTextEdit {{ font-family: Consolas, "Cascadia Mono", monospace; font-size: {small}pt; background-color: {t['surface2']}; }}
    QSpinBox, QDoubleSpinBox {{ padding-right: {px(28)}px; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: {px(26)}px; border: none; background: transparent; }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: {px(26)}px; border: none; background: transparent; }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({chev_up}); width: {arrow}px; height: {arrow}px; }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({chev_down}); width: {arrow}px; height: {arrow}px; }}
    QComboBox {{ padding-right: {px(30)}px; }}
    QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: {px(30)}px; border: none; }}
    QComboBox::down-arrow {{ image: url({chev_down}); width: {arrow}px; height: {arrow}px; }}
    QComboBox QAbstractItemView {{
        background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: 8px; padding: {px(4)}px; outline: 0;
        selection-background-color: {t['accent_soft']}; selection-color: {t['text']};
    }}
    QCheckBox::indicator {{ width: {ind}px; height: {ind}px; border: 1px solid {t['border_strong']}; border-radius: 5px; background-color: {t['surface']}; }}
    QCheckBox::indicator:hover {{ border-color: {t['accent']}; }}
    QCheckBox::indicator:checked {{ background-color: {t['accent']}; border-color: {t['accent']}; image: url({check}); }}
    QCheckBox::indicator:disabled {{ background-color: {t['bg']}; border-color: {t['border']}; }}

    QTabWidget::pane {{ border: none; background: transparent; top: 0px; }}
    QTabBar {{ background: transparent; }}
    QTabBar::tab {{ background: transparent; color: {t['muted']}; padding: {px(10)}px {px(20)}px; margin-right: 4px; border: none; border-bottom: 3px solid transparent; font-weight: 600; }}
    QTabBar::tab:hover {{ color: {t['text']}; }}
    QTabBar::tab:selected {{ color: {t['accent']}; border-bottom: 3px solid {t['accent']}; }}

    QMainWindow::separator {{ background-color: transparent; width: 8px; height: 8px; }}
    QMainWindow::separator:hover {{ background-color: {t['accent_soft']}; border-radius: 3px; }}
    QDockWidget {{ font-weight: 600; color: {t['muted']}; }}
    QDockWidget::title {{ background-color: {t['surface2']}; border: 1px solid {t['border']}; border-radius: 8px; padding: {px(6)}px {px(10)}px; text-align: left; }}
    QSplitter::handle {{ background-color: transparent; }}
    QSplitter::handle:hover {{ background-color: {t['accent_soft']}; border-radius: 3px; }}
    QScrollArea {{ background: transparent; border: none; }}
    QScrollBar:vertical {{ width: {px(14)}px; background: transparent; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {t['border_strong']}; border-radius: 5px; min-height: 40px; margin: 0 2px; }}
    QScrollBar::handle:vertical:hover {{ background: {t['muted']}; }}
    QScrollBar:horizontal {{ height: {px(14)}px; background: transparent; margin: 2px; }}
    QScrollBar::handle:horizontal {{ background: {t['border_strong']}; border-radius: 5px; min-width: 40px; margin: 2px 0; }}
    QScrollBar::handle:horizontal:hover {{ background: {t['muted']}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; background: none; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

    QTreeView, QListWidget, QListView, QTableWidget, QTableView {{
        background-color: {t['surface']}; border: none; outline: 0; alternate-background-color: {t['surface2']};
        selection-background-color: {t['accent_soft']}; selection-color: {t['text']};
    }}
    QTreeView::item, QListView::item {{ padding: {px(6)}px {px(4)}px; border-radius: 6px; }}
    QTreeView::item:hover, QListView::item:hover {{ background-color: {t['surface2']}; }}
    QTreeView::item:selected, QListView::item:selected {{ background-color: {t['accent_soft']}; color: {t['text']}; }}
    QTreeView::branch:closed:has-children {{ image: url({chev_right}); }}
    QTreeView::branch:open:has-children {{ image: url({chev_down}); }}
    QTableView {{ gridline-color: {t['border']}; }}
    QTableView::item {{ padding: {px(7)}px; }}
    QHeaderView::section {{ background-color: {t['surface2']}; color: {t['muted']}; border: none; border-bottom: 1px solid {t['border']}; padding: {px(9)}px {px(7)}px; font-weight: 600; }}
    QTableCornerButton::section {{ background-color: {t['surface2']}; border: none; }}
    QProgressBar {{ background-color: {t['surface2']}; border: 1px solid {t['border']}; border-radius: 8px; min-height: {px(16)}px; text-align: center; }}
    QProgressBar::chunk {{ background-color: {t['accent']}; border-radius: 7px; }}
    QStatusBar {{ background-color: {t['surface']}; color: {t['muted']}; border-top: 1px solid {t['border']}; }}
    QStatusBar::item {{ border: none; }}
    QMessageBox {{ background-color: {t['surface']}; }}
    """


GLOBAL_STYLE = ""                                # kept for old imports; the real style sheet is built by stylesheet() for the current theme


def resolve(mode: str) -> str:
    """"light" / "dark" for a mode ("system", "light", "dark"). "system" asks Windows (through Qt 6.5+); an unknown answer means light."""
    if mode in ("light", "dark"):
        return mode
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QGuiApplication
        hints = QGuiApplication.styleHints()
        if hints is not None:
            if hasattr(hints, "unsetColorScheme"):
                hints.unsetColorScheme()                  # follow the system again after an earlier forced choice
            return "dark" if hints.colorScheme() == Qt.ColorScheme.Dark else "light"
    except Exception:  # noqa: BLE001  an older Qt without color scheme support simply gets the light theme
        pass
    return "light"


def apply(app, mode: str = "system", size: str | None = None) -> str:
    """Give the program its look and return the theme that was applied ("light" or "dark"). Call before the first window is created and again to switch.
    `size` is a key of SIZES; None keeps the current one."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QGuiApplication
    chosen = resolve(mode)
    hints = QGuiApplication.styleHints()
    if mode in ("light", "dark") and hints is not None and hasattr(hints, "setColorScheme"):
        hints.setColorScheme(Qt.ColorScheme.Dark if chosen == "dark" else Qt.ColorScheme.Light)      # also makes the title bar match
    _set(chosen, size or _size)
    app.setPalette(palette(chosen))
    app.setFont(qfont())
    app.setStyleSheet(stylesheet())
    try:                                                  # node geometry follows the text size (nodes must be wide enough for their labels)
        from . import canvas
        canvas.set_metrics(SCALE)
    except ImportError:
        pass
    return chosen
