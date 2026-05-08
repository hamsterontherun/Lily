"""
app.py — ILI-AutoEval entry point.
Launch: python app.py
"""

from __future__ import annotations

import pathlib
import sys

# Ensure the project root is on the path
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from ui.main_window import MainWindow


def main() -> None:
    MainWindow()


if __name__ == '__main__':
    main()
