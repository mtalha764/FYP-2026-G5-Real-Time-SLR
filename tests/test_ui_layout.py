"""UI check: every button's text fits and nothing is squashed, on a small screen.
Run:  python tests/test_ui_layout.py   (or pytest)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def check(cond, text):
    print(("  PASS  " if cond else "  FAIL  ") + text)
    assert cond, text


def test_layout_small_screen():
    print("UI layout on a 1280x680 window")
    from PySide6.QtWidgets import QAbstractButton, QApplication, QCheckBox, QComboBox, QLabel, QSlider, QWidget
    app = QApplication.instance() or QApplication([])
    import gui_app
    w = gui_app.MainWindow(demo=True)
    w.resize(1280, 680)
    w.show()
    cut, squashed = set(), set()
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        for _ in range(3):
            app.processEvents()
        for x in w.findChildren(QWidget):
            if not x.isVisible() or x.width() < 4:
                continue
            if isinstance(x, QAbstractButton) and not isinstance(x, QCheckBox) and x.text():
                need = x.sizeHint().width()       # Qt's own size for the whole text, icon and padding
                if need > x.width() + 2:
                    cut.add(f"{w.tabs.tabText(i)}: {x.text()!r} needs {need}px, has {x.width()}")
            if isinstance(x, (QAbstractButton, QComboBox, QSlider, QLabel)):
                hint = x.minimumSizeHint().height()
                if hint > 0 and x.height() < hint - 3:
                    squashed.add(f"{w.tabs.tabText(i)}: {type(x).__name__} {getattr(x, 'text', lambda: '')()!r}")
    check(not cut, "all button text fits" + (": " + "; ".join(sorted(cut)) if cut else ""))
    check(not squashed, "nothing squashed (side tabs scroll instead)" + (": " + "; ".join(sorted(squashed)) if squashed else ""))
    w.close()


if __name__ == "__main__":
    test_layout_small_screen()
    print("\nUI layout check passed.")
