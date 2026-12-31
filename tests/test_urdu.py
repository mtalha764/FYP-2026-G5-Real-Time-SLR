"""Tests for Urdu support. Run from the project folder:   python tests/test_urdu.py   (or pytest)

Checks the interface translations, Urdu output text, Urdu sign names, and that English mode is unchanged.
No camera, microphone or internet needed.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sign_engine as se  # noqa: E402
import urdu  # noqa: E402


def check(cond, text):
    print(("  PASS  " if cond else "  FAIL  ") + text)
    assert cond, text


def test_translations():
    print("1. Interface translations")
    urdu.LANG = "ur"
    try:
        check(urdu.tr("▶  Start") == "▶  شروع کریں", "icon kept, word translated: ▶  Start")
        check(urdu.tr("Select a patient first.") == "پہلے مریض منتخب کریں۔", "Urdu full stop added")
        check(urdu.tr("💾 Save to file...").endswith("..."), "ellipsis kept as ...")
        check(urdu.tr("Recording BOOK with both hands: 12/40") == "BOOK (دونوں ہاتھ) ریکارڈ ہو رہا ہے: 12/40",
              "changing message translated by pattern")
        check(urdu.tr("Wrong username or password. 3 attempt(s) left before the account locks.").startswith("صارف نام"),
              "sign-in error translated")
        check(urdu.tr("Some brand-new text") == "Some brand-new text", "unknown text left as it is")
        check(urdu.tr("شکریہ") == "شکریہ", "Urdu text left as it is")
        missing = [k for k in ("Start", "Train", "Sign in", "Password", "Save", "Cancel", "Yes", "No") if urdu.tr(k) == k]
        check(not missing, f"common words all translated {missing or ''}")
    finally:
        urdu.LANG = "en"
    check(urdu.tr("▶  Start") == "▶  Start", "English mode: nothing changes")


def test_output_text():
    print("2. Urdu output text")
    tmp = tempfile.mkdtemp()
    store = urdu.UrduMeaningStore(os.path.join(tmp, "meanings_ur.json"))
    check(urdu.urdu_for("THANK YOU") == "شکریہ", "THANK YOU -> شکریہ")
    check(urdu.urdu_for("PSL SHUKRIYA") == "شکریہ", "PSL SHUKRIYA -> شکریہ (prefix removed)")
    check(urdu.urdu_for("PSL ALIF") == "ا", "PSL ALIF -> ا")
    check(urdu.urdu_for("I") is None, "the letter I is not turned into a word")
    store.set("STOP", "رک جاؤ")
    check(urdu.urdu_for("STOP", store) == "رک جاؤ", "your own Urdu meaning wins over the built-in list")
    check(urdu.UrduMeaningStore(store.path).get("STOP") == "رک جاؤ", "your Urdu meanings are saved to disk")

    b = se.SentenceBuilder(se.MeaningStore(os.path.join(tmp, "m.json")), store)
    b.language = "ur"
    for s in ["HELLO", "PSL ALIF", "PSL BAY", "SPACE", "THANK YOU"]:
        b.add(s)
    check(b.sentence == "السلام علیکم اب شکریہ ", f"Urdu sentence built: {b.sentence!r}")
    b.add("DELETE")
    check(b.sentence == "السلام علیکم اب شکریہ", "DELETE still works")

    e = se.SentenceBuilder(se.MeaningStore(os.path.join(tmp, "m2.json")))
    for s in ["H", "I", "SPACE", "THANK YOU"]:
        e.add(s)
    check(e.sentence == "Hi thank you ", f"English mode unchanged: {e.sentence!r}")


def test_sign_names():
    print("3. Urdu sign names")
    check(se.clean_sign_name("شکریہ") == "شکریہ", "Urdu word accepted as a sign name")
    check(se.clean_sign_name("ب") == "ب", "single Urdu letter accepted")
    check(se.clean_sign_name("PSL گھر") == "PSL گھر", "mixed PSL + Urdu accepted")
    check(se.clean_sign_name("thank you") == "THANK YOU", "English names still work")
    try:
        se.clean_sign_name("hello!!")
        ok = False
    except ValueError:
        ok = True
    check(ok, "invalid characters still refused")


def test_speech_fallback():
    print("4. Urdu speech")
    result = urdu.speak_urdu("")
    check(result is None, "empty text: nothing to say")
    check(urdu.is_urdu("شکریہ") and not urdu.is_urdu("thanks"), "Urdu text is detected for the Urdu voice")


def test_window_both_languages():
    print("5. App window in English and Urdu")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import gui_app
    urdu.LANG = "en"
    w = gui_app.MainWindow(demo=True)
    w.show()
    app.processEvents()
    check(w.start_btn.text().endswith("Start"), "English window: buttons in English")
    w.out_lang_combo.setCurrentIndex(w.out_lang_combo.findData("ur"))
    w._output_language_chosen()
    w.add_to_sentence("THANK YOU")
    check("شکریہ" in w.sentence_edit.toPlainText(), "Urdu output works in the English window")
    from PySide6.QtCore import Qt
    check(w.sentence_edit.layoutDirection() == Qt.LayoutDirection.RightToLeft, "Urdu text box is right to left")
    w.out_lang_combo.setCurrentIndex(w.out_lang_combo.findData("en"))
    w._output_language_chosen()
    gui_app.save_settings(output_language="en")
    w.close()





def test_yes_no_in_urdu():
    print("6. Yes/No questions in Urdu mode")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    saved = {n: getattr(QMessageBox, n) for n in ("information", "warning", "critical", "question")}
    urdu.install(app, "ur")
    seen = {}

    def answer():
        box = app.activeModalWidget()
        seen["yes"] = box.button(QMessageBox.StandardButton.Yes) is not None
        seen["no"] = box.button(QMessageBox.StandardButton.No) is not None
        seen["text"] = box.button(QMessageBox.StandardButton.Yes).text() if seen["yes"] else ""
        box.button(QMessageBox.StandardButton.Yes).click()
    try:
        QTimer.singleShot(200, answer)
        result = QMessageBox.question(None, "Test", "Restart now?")
        check(seen.get("yes") and seen.get("no"), "question shows Yes and No (was only OK: the language switch bug)")
        check(seen.get("text") == "ہاں", "buttons in Urdu")
        check(result == QMessageBox.StandardButton.Yes, "answering Yes returns Yes")
    finally:
        urdu.LANG = "en"
        for n, f in saved.items():
            setattr(QMessageBox, n, f)
        app.setLayoutDirection(app.layoutDirection().LeftToRight)


def test_asl_psl_choice():
    print("7. Sign language: ASL / PSL / both")
    import numpy as np
    rng = np.random.default_rng(2)
    labels, samples = [], []
    for sign, curls in (("A", [0.5, 1, 1, 1, 1]), ("L", [0, 0, 1, 1, 1]),
                        ("PSL BAY", [1, 0, 0, 0, 0]), ("PSL DAL", [0, 1, 1, 1, 0])):
        for _ in range(40):
            labels.append(sign)
            samples.append(se.pack_hands([se.synthesize_hand(curls, 0.25, rng=rng)]))
    model = se.CustomClassifier(path=os.path.join(tempfile.mkdtemp(), "m.joblib"))
    model.train(labels, np.stack(samples))
    rec = se.Recognizer()
    rec.custom, rec.use_custom = model, True
    probe = se.synthesize_hand([0.5, 1, 1, 1, 1], 0.25, rng=rng)       # an ASL "A"
    rec.alphabet = "both"
    check(rec.classify(probe)[0] == "A", "both: ASL A recognised")
    rec.alphabet = "psl"
    check(se.is_psl_label(rec.classify(probe)[0]), f"PSL only: answer is a PSL sign ({rec.classify(probe)[0]})")
    probe2 = se.synthesize_hand([1, 0, 0, 0, 0], 0.25, rng=rng)        # PSL BAY shape
    rec.alphabet = "asl"
    check(not se.is_psl_label(rec.classify(probe2)[0]), "ASL only: never answers a PSL sign")
    check(rec.alphabet_ready, "ASL ready")
    asl_only = se.CustomClassifier(path=os.path.join(tempfile.mkdtemp(), "m2.joblib"))
    asl_only.train(labels[:80], np.stack(samples[:80]))
    rec.custom = asl_only
    rec.alphabet = "psl"
    check(not rec.alphabet_ready and rec.classify(probe2)[0] == "UNKNOWN",
          "PSL chosen but no PSL signs trained: says so instead of showing an ASL letter")
    check(urdu.urdu_for("PSL BAY") == "ب", "PSL BAY is shown as ب")


if __name__ == "__main__":
    test_translations()
    test_output_text()
    test_sign_names()
    test_speech_fallback()
    test_window_both_languages()
    test_yes_no_in_urdu()
    test_asl_psl_choice()
    print("\nAll Urdu tests passed.")
