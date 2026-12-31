"""Tests for the PSL Chart tab. Run:  python tests/test_psl_chart.py   (or pytest)"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def check(cond, text):
    print(("  PASS  " if cond else "  FAIL  ") + text)
    assert cond, text


def test_psl_chart():
    print("PSL chart")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import sign_engine as se
    import psl_chart
    rng = np.random.default_rng(0)
    store = se.SampleStore(os.path.join(tempfile.mkdtemp(), "s.csv"))
    check(psl_chart.chart_entries(store) == [], "no PSL samples: empty chart")
    for sign, curls in (("PSL BAY", [1, 0, 0, 0, 0]), ("PSL ALIF", [0.5, 1, 1, 1, 1]), ("PSL MEEM", [0.8, 0.7, 0.7, 0.7, 0.2])):
        for _ in range(12):
            store.add(sign, se.synthesize_hand(curls, 0.3, rng=rng))
    for _ in range(12):
        store.add("PSL SHUKRIYA", se.synthesize_two_hands([1, 0, 0, 0, 0], [1, 0, 0, 0, 0], rng=rng))
        store.add("شکریہ", se.synthesize_hand([1, 0, 0, 0, 0], 0.2, rng=rng))
        store.add("A", se.synthesize_hand([0.5, 1, 1, 1, 1], 0.2, rng=rng))
    entries = psl_chart.chart_entries(store)
    names = [e[0] for e in entries]
    check(names[:3] == ["PSL ALIF", "PSL BAY", "PSL MEEM"], f"letters in Urdu alphabet order: {names[:3]}")
    check("A" not in names, "ASL letters are not on the PSL chart")
    check("شکریہ" in names and "PSL SHUKRIYA" in names, "PSL words and Urdu-named signs included")
    check(all(e[3] == 12 for e in entries), "sample counts shown")
    check(se.hand_count(dict((e[0], e[2]) for e in entries)["PSL SHUKRIYA"]) == 2, "two-hand sign drawn with both hands")
    img = psl_chart.render_chart(entries, title="test")
    check(not img.isNull() and img.width() > 1000, f"chart picture drawn ({img.width()}x{img.height()})")
    view = psl_chart.PslChartView(store)
    view.show()
    app.processEvents()
    check(view.image is not None and "3 letters" in view.info.text(), f"tab shows the chart: {view.info.text()[:60]}")
    view.close()


if __name__ == "__main__":
    test_psl_chart()
    print("\nAll PSL chart tests passed.")
