"""Colors and global style. The palette keeps the original design (pink, mint, off-white) and lives only here, so changing colors means editing this one file."""

PINK = "#E5C1C5"       # Primary buttons, selection outline
MINT = "#C3E2DD"       # Borders, hover
CREAM = "#F2EEE5"      # Panel and node background
CYAN = "#6ECEDA"       # Edges and ports
GREEN = "#B5DDBE"      # Primary action (run)
TEXT = "#333333"
MUTED = "#888888"
ERROR = "#D9534F"
WHITE = "#FFFFFF"

GLOBAL_STYLE = f"""
    QMainWindow {{ background-color: {WHITE}; }}
    QGroupBox {{
        font-weight: bold; border: 1px solid {MINT}; border-radius: 8px;
        margin-top: 10px; background-color: {CREAM};
    }}
    QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; color: {TEXT}; }}
    QPushButton {{
        background-color: {PINK}; color: {TEXT}; border-radius: 5px; padding: 8px 14px; font-weight: bold;
    }}
    QPushButton#primary {{ background-color: {GREEN}; }}
    QPushButton#primary:hover {{ background-color: {MINT}; }}
    QSplitter::handle {{ background-color: transparent; }}
    QSplitter::handle:hover {{ background-color: {MINT}; }}
    QMenuBar {{ background-color: {WHITE}; color: {TEXT}; }}
    QMenuBar::item:selected, QMenu::item:selected {{ background-color: {MINT}; color: {TEXT}; }}
    QMenu {{ background-color: {WHITE}; color: {TEXT}; border: 1px solid {MINT}; }}
    QStatusBar {{ background-color: {CREAM}; color: {TEXT}; }}
    QToolTip {{ background-color: {WHITE}; color: {TEXT}; border: 1px solid {MINT}; }}
    QPushButton:hover {{ background-color: {MINT}; color: {TEXT}; }}
    QPushButton:checked {{ background-color: {CYAN}; color: {TEXT}; }}
    QPushButton:disabled {{ background-color: #DDD; color: #999; }}
    QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {{
        background-color: {WHITE}; border: 1px solid {MINT}; border-radius: 4px;
        padding: 4px; color: {TEXT}; min-height: 20px;
    }}
    QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{
        background-color: #EEE; border-color: #DDD; color: #AAA;
    }}
    QLabel {{ color: {TEXT}; font-weight: bold; }}
    QLabel:disabled, QCheckBox:disabled {{ color: #AAA; }}
    QCheckBox {{ color: {TEXT}; font-weight: bold; }}
"""
