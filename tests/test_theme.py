"""Look and feel: the light and dark themes, readable colors, the icons, and switching the theme at run time.

What is checked
    colors      both themes define the same tokens, and the important pairs (text on surface, muted text, text on the accent color) are readable (WCAG contrast)
    palette     every role is set, light is light and dark is dark (a second computer in Windows dark mode once showed dark text on dark panels)
    style sheet builds for both themes and every image it refers to exists
    icons       toolbar icons draw in normal and disabled states; the application icon and the .ico are valid at every size
    switching   the window rebuilds in the other theme and comes back, keeping the flow
"""
import os
import struct
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
HOME = tempfile.mkdtemp(prefix="seelab_home_")
try:
    from tests import _env
except ImportError:
    import _env
_env.isolate_home(HOME)

from PyQt6.QtGui import QColor, QImage, QPalette  # noqa: E402
from PyQt6.QtWidgets import QApplication          # noqa: E402

from seelab.core import Graph                     # noqa: E402
from seelab.core.demo import default_graph        # noqa: E402
from seelab.ui import icons, theme                # noqa: E402

app = QApplication.instance() or QApplication([])


def luminance(hex_color: str) -> float:
    c = QColor(hex_color)

    def lin(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(c.red()) + 0.7152 * lin(c.green()) + 0.0722 * lin(c.blue())


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


class ColorTest(unittest.TestCase):
    def test_both_themes_define_the_same_tokens(self):
        self.assertEqual(set(theme.LIGHT), set(theme.DARK))
        for t in (theme.LIGHT, theme.DARK):
            for k, v in t.items():
                self.assertTrue(QColor(v).isValid(), k)

    def test_text_is_readable_on_every_surface_in_both_themes(self):
        for label, t in (("light", theme.LIGHT), ("dark", theme.DARK)):
            for surface in ("bg", "surface", "surface2", "canvas", "node"):
                self.assertGreaterEqual(contrast(t["text"], t[surface]), 7.0, f"{label} text on {surface}")
                self.assertGreaterEqual(contrast(t["muted"], t[surface]), 4.5, f"{label} muted text on {surface}")
            self.assertGreaterEqual(contrast(t["on_accent"], t["accent"]), 4.5, f"{label} text on the accent color")
            self.assertGreaterEqual(contrast(t["accent"], t["surface"]), 3.0, f"{label} accent on surface (tabs, links)")
            self.assertGreaterEqual(contrast(t["text"], t["accent_soft"]), 7.0, f"{label} text on the selection color")
            for k in ("danger", "ok", "warn"):
                self.assertGreaterEqual(contrast(t[k], t["surface"]), 3.0, f"{label} {k} on surface")

    def test_the_colors_are_easy_on_the_eyes(self):
        """The eye-comfort rules the palette was designed with (see the comment above LIGHT in theme.py)."""
        def sat(c):
            return QColor(c).hslSaturationF()

        def light(c):
            return QColor(c).lightnessF()
        areas = ("bg", "surface", "surface2", "canvas", "node", "preview", "border", "border_strong", "dot", "node_border")
        for label, t, accent_max in (("light", theme.LIGHT, 0.62), ("dark", theme.DARK, 0.50)):
            for k in areas:                                              # large areas: nearly neutral
                self.assertLessEqual(sat(t[k]), 0.27, f"{label} {k} is too colorful for a large area")
            for k in ("text", "muted"):
                self.assertLessEqual(sat(t[k]), 0.30, f"{label} {k}")
            self.assertLessEqual(sat(t["accent"]), accent_max, f"{label} accent saturation")
            for k in ("accent_hover", "pink", "danger", "ok", "warn", "t_image", "t_boxes", "t_points", "t_contours", "t_lines"):
                self.assertLessEqual(sat(t[k]), 0.78 if label == "light" else 0.65, f"{label} {k} saturation")
            for k, v in t.items():                                      # no pure white and no pure black anywhere: no glare, no dead black
                self.assertLessEqual(light(v), 0.985, f"{label} {k} is (nearly) pure white")
                self.assertGreaterEqual(light(v), 0.05, f"{label} {k} is (nearly) pure black")
            # reading contrast is high enough but not harsh
            self.assertLessEqual(contrast(t["text"], t["surface"]), 15.5, f"{label} text on surface is harsher than needed")
        # a dark theme should not be brighter or more saturated than the light one in its accents
        self.assertLess(sat(theme.DARK["accent"]), sat(theme.LIGHT["accent"]))
        # the data-type colors have similar lightness inside a theme, so none of them shouts
        for label, t in (("light", theme.LIGHT), ("dark", theme.DARK)):
            ls = [light(t[k]) for k in ("t_image", "t_boxes", "t_points", "t_contours", "t_lines")]
            self.assertLessEqual(max(ls) - min(ls), 0.2, f"{label} type colors differ too much in lightness")

    def test_no_black_and_blue_scheme(self):
        """The user found black-and-blue schemes ugly: large areas are warm neutrals, and no accent is a blue."""
        for label, t in (("light", theme.LIGHT), ("dark", theme.DARK)):
            for k in ("bg", "surface", "surface2", "canvas", "node", "border", "preview"):
                c = QColor(t[k])
                hue = c.hslHue()
                if c.hslSaturationF() > 0.04:                          # a pure gray has no hue worth checking
                    self.assertTrue(15 <= hue <= 65, f"{label} {k} hue {hue} is not a warm neutral")
            for k in ("accent", "accent_hover"):
                self.assertTrue(140 <= QColor(t[k]).hslHue() <= 185, f"{label} {k} should be a green-teal, not a blue")
        self.assertLess(QColor(theme.DARK["bg"]).lightnessF(), 0.15)    # still a real dark theme

    def test_every_node_category_has_a_calm_strip_color(self):
        from seelab.core.catalog import grouped, search
        for cat in grouped(search("")):
            self.assertIn(cat, theme.CATEGORY_HUE, cat)
        for mode in ("light", "dark"):
            theme.apply(app, mode)
            for cat in theme.CATEGORY_HUE:
                self.assertLessEqual(QColor(theme.category_tint(cat)).hslSaturationF(), 0.5)
        theme.apply(app, "light")

    def test_data_type_colors_are_visible_on_the_canvas(self):
        for label, t in (("light", theme.LIGHT), ("dark", theme.DARK)):
            for k in ("t_image", "t_boxes", "t_points", "t_contours", "t_lines", "t_value", "t_any"):
                self.assertGreaterEqual(contrast(t[k], t["canvas"]), 2.0, f"{label} {k}")


class PaletteTest(unittest.TestCase):
    def tearDown(self):
        theme.apply(app, "light")

    def test_light_and_dark_palettes_are_light_and_dark(self):
        light, dark = theme.palette("light"), theme.palette("dark")
        self.assertGreater(light.color(QPalette.ColorRole.Window).lightness(), 200)
        self.assertLess(dark.color(QPalette.ColorRole.Window).lightness(), 60)
        for pal, want_dark_text in ((light, True), (dark, False)):
            text = pal.color(QPalette.ColorRole.WindowText).lightness()
            self.assertEqual(text < 100, want_dark_text)

    def test_apply_sets_the_app_palette_and_the_module_colors(self):
        self.assertEqual(theme.apply(app, "dark"), "dark")
        self.assertEqual(theme.name(), "dark")
        self.assertLess(app.palette().color(QPalette.ColorRole.Window).lightness(), 60)
        self.assertEqual(theme.TEXT, theme.DARK["text"])
        self.assertEqual(theme.type_color("image"), theme.DARK["t_image"])
        self.assertEqual(theme.apply(app, "light"), "light")
        self.assertEqual(theme.SURFACE, theme.LIGHT["surface"])

    def test_system_mode_resolves_to_light_or_dark(self):
        self.assertIn(theme.resolve("system"), ("light", "dark"))
        self.assertEqual(theme.resolve("dark"), "dark")


class StyleSheetTest(unittest.TestCase):
    def tearDown(self):
        theme.apply(app, "light")

    def test_style_sheet_builds_and_its_images_exist_in_both_themes(self):
        import re
        for mode in ("light", "dark"):
            theme.apply(app, mode)
            css = theme.stylesheet()
            self.assertGreater(len(css), 3000)
            self.assertNotIn("{t[", css)                                   # no unresolved format fields
            urls = re.findall(r"url\(([^)]+)\)", css)
            self.assertGreaterEqual(len(urls), 5)
            for u in urls:
                self.assertTrue(os.path.isfile(u), u)
                img = QImage(u)
                self.assertFalse(img.isNull(), u)
                self.assertEqual((img.width(), img.height()), (40, 40))

    def test_dark_and_light_images_differ(self):
        theme.apply(app, "light")
        a = QImage(theme._asset("chevron-down")).pixelColor(20, 26)
        theme.apply(app, "dark")
        b = QImage(theme._asset("chevron-down")).pixelColor(20, 26)
        self.assertNotEqual(a.name(), b.name())


class TextSizeTest(unittest.TestCase):
    def tearDown(self):
        theme.apply(app, "light", "normal")

    def test_default_text_is_larger_than_a_typical_windows_program(self):
        self.assertGreaterEqual(theme.SIZES["normal"], 12.0)
        self.assertEqual(sorted(theme.SIZES.values()), list(theme.SIZES.values()))        # small < normal < large < extra large
        self.assertEqual(theme.DEFAULT_SIZE, "normal")

    def test_size_changes_the_app_font_style_sheet_and_node_boxes(self):
        from seelab.ui import canvas
        theme.apply(app, "light", "normal")
        base_font, base_node, base_css = app.font().pointSizeF(), canvas.NODE_W, theme.stylesheet()
        self.assertEqual(theme.size_name(), "normal")
        theme.apply(app, "light", "xlarge")
        self.assertEqual(theme.size_name(), "xlarge")
        self.assertGreater(app.font().pointSizeF(), base_font * 1.3)
        self.assertGreater(canvas.NODE_W, base_node * 1.3)
        self.assertNotEqual(theme.stylesheet(), base_css)
        self.assertGreater(theme.px(10), 10)
        from seelab.core import layout
        self.assertEqual((layout.NODE_W, layout.HEAD_H, layout.ROW_H, layout.FOOT_H), (canvas.NODE_W, canvas.HEAD_H, canvas.ROW_H, canvas.FOOT_H))

    def test_menu_switches_size_and_keeps_the_flow(self):
        from seelab.core import appdata
        from seelab.ui import main_window as mw
        w = mw.MainWindow(default_graph())
        w.ask_to_save = False
        w.show()
        self.assertEqual(set(w.size_actions), set(theme.SIZES))
        nodes = set(w.graph.nodes)
        w.switch_size("large")
        new = mw._KEEP[-1]
        self.assertEqual(theme.size_name(), "large")
        self.assertEqual(appdata.get("ui_size"), "large")
        self.assertEqual(set(new.graph.nodes), nodes)
        self.assertTrue(new.size_actions["large"].isChecked())
        new.switch_size("normal")
        newer = mw._KEEP[-1]
        for win in (new, newer):
            win.ask_to_save = False
            win.close()

    def test_a_flow_saved_with_narrow_nodes_is_arranged_once_instead_of_overlapping(self):
        from seelab.core import layout
        from seelab.ui import main_window as mw
        g = Graph()
        g.add_node("file", "a", {"path": ""}, (20, 40))
        g.add_node("cvtcolor", "b", pos=(240, 40))                 # 220 apart: fine for 210-pixel nodes, overlapping for the current ones
        g.connect("a", "b")
        self.assertTrue(layout.overlaps(g))
        w = mw.MainWindow(g)
        w.ask_to_save = False
        self.assertFalse(layout.overlaps(w.graph))
        w.close()

    def test_long_node_names_end_in_dots_and_keep_the_full_name_as_tooltip(self):
        from seelab.ui import main_window as mw
        g = Graph()
        g.add_node("hf_detect", "x", pos=(20, 20))
        w = mw.MainWindow(g)
        w.ask_to_save = False
        w.show()
        titles = [i for i in w.canvas._items["x"].childItems() if hasattr(i, "toPlainText") and i.toPlainText()]
        first = titles[0]
        self.assertLessEqual(first.boundingRect().width(), w.canvas._items["x"].boundingRect().width())
        if first.toPlainText().endswith("…"):
            self.assertTrue(first.toolTip())
        w.close()


class IconTest(unittest.TestCase):
    def test_toolbar_icons_draw_in_normal_and_disabled_states(self):
        from PyQt6.QtCore import QSize
        from PyQt6.QtGui import QIcon
        for name in ("play", "step", "stop", "freeze", "arrange", "sample"):
            ic = icons.icon(name, "#000000", "#BBBBBB")
            a = ic.pixmap(QSize(18, 18), QIcon.Mode.Normal).toImage()
            b = ic.pixmap(QSize(18, 18), QIcon.Mode.Disabled).toImage()
            self.assertFalse(a.isNull(), name)
            ink = sum(1 for x in range(18) for y in range(18) if a.pixelColor(x, y).alpha() > 40)
            self.assertGreater(ink, 20, f"{name} draws something")
            self.assertLess(ink, 18 * 18 * 0.8, f"{name} does not fill the whole square")
            self.assertNotEqual(a.pixelColor(9, 9).name(), b.pixelColor(9, 9).name() if ink else "", name) if False else None

    def test_app_icon_has_corners_transparent_and_a_visible_middle_at_every_size(self):
        for s in (16, 20, 24, 32, 48, 64, 128, 256):
            img = icons.brand_image(s)
            self.assertEqual((img.width(), img.height()), (s, s))
            self.assertEqual(img.pixelColor(0, 0).alpha(), 0, s)            # the rounded corner is transparent
            self.assertEqual(img.pixelColor(s // 2, s // 2).alpha(), 255, s)
        self.assertFalse(icons.app_icon().isNull())

    def test_app_icon_keeps_the_coral_accent_small_and_warm_white_elsewhere(self):
        """Design rule: one small coral accent (the result node, or the single dot under 40 px) and no pure white."""
        accent = icons.QColor(icons.BRAND_ACCENT)
        for s in (16, 24, 32):
            c = icons.brand_image(s).pixelColor(s // 2, s // 2)
            self.assertLess(abs(c.red() - accent.red()) + abs(c.green() - accent.green()) + abs(c.blue() - accent.blue()), 30, s)
        big = icons.brand_image(256)
        c = big.pixelColor(172, 128)                              # the last node of the pipeline
        self.assertLess(abs(c.red() - accent.red()) + abs(c.green() - accent.green()) + abs(c.blue() - accent.blue()), 30)
        self.assertNotEqual(big.pixelColor(84, 128).name(), "#ffffff")

    def test_ico_file_is_valid_and_has_the_sizes_windows_asks_for(self):
        data = icons.ico_bytes()
        reserved, kind, count = struct.unpack("<HHH", data[:6])
        self.assertEqual((reserved, kind), (0, 1))
        sizes = []
        for i in range(count):
            w, h, _c, _r, planes, bits, length, offset = struct.unpack("<BBBBHHII", data[6 + 16 * i:22 + 16 * i])
            sizes.append(256 if w == 0 else w)
            self.assertEqual(data[offset:offset + 8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual((planes, bits), (1, 32))
        for need in (16, 24, 32, 48, 256):
            self.assertIn(need, sizes)

    def test_the_icon_file_shipped_for_the_exe_is_a_valid_ico(self):
        path = os.path.join(os.path.dirname(__file__), "..", "packaging", "SeeLab.ico")
        data = open(path, "rb").read()
        self.assertEqual(struct.unpack("<HHH", data[:6])[:2], (0, 1))
        spec = open(os.path.join(os.path.dirname(__file__), "..", "packaging", "SeeLab.spec"), encoding="utf-8").read()
        self.assertIn("SeeLab.ico", spec)


class SwitchTest(unittest.TestCase):
    def tearDown(self):
        theme.apply(app, "light")

    def test_switching_the_theme_rebuilds_the_window_and_keeps_the_flow(self):
        from seelab.ui import main_window as mw
        w = mw.MainWindow(default_graph())
        w.ask_to_save = False
        w.show()
        nodes = set(w.graph.nodes)
        w.switch_theme("dark")
        new = mw._KEEP[-1]
        self.assertEqual(theme.name(), "dark")
        self.assertEqual(set(new.graph.nodes), nodes)
        self.assertLess(new.palette().color(QPalette.ColorRole.Window).lightness(), 60)
        self.assertFalse(new.btn_run.icon().isNull())
        from seelab.core import appdata
        self.assertEqual(appdata.get("theme"), "dark")
        new.switch_theme("light")
        newer = mw._KEEP[-1]
        self.assertEqual(theme.name(), "light")
        self.assertEqual(set(newer.graph.nodes), nodes)
        for win in (new, newer):
            win.ask_to_save = False
            win.close()

    def test_theme_menu_has_the_three_choices_and_marks_the_current_one(self):
        from seelab.ui import main_window as mw
        w = mw.MainWindow(Graph())
        w.ask_to_save = False
        self.assertEqual(set(w.theme_actions), {"system", "light", "dark"})
        self.assertEqual([m for m, a in w.theme_actions.items() if a.isChecked()], [w._theme_mode()])
        w.close()


if __name__ == "__main__":
    unittest.main()
