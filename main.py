"""Interview Assistant - Main Entry Point."""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from ui.main_window import MainWindow
from utils.logger import setup_logger


def main() -> None:
    logger = setup_logger()
    logger.info("Starting Interview Assistant...")

    app = QApplication(sys.argv)
    app.setApplicationName("InterviewAssistant")
    app.setOrganizationName("InterviewAssistant")

    # Set default font explicitly (avoids QFont::setPointSize warning
    # when system fonts are misconfigured)
    default_font = QFont("Microsoft YaHei", 10)
    default_font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(default_font)

    # High DPI support
    if hasattr(Qt.ApplicationAttribute, "AA_UseHighDpiPixmaps"):
        app.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

    window = MainWindow()
    window.show()

    logger.info("Application started successfully")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
