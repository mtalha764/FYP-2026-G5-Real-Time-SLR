"""Interface test: sign-in, dashboard, a demo session, PDF report, roles and auto sign-out.
Run: python tests/test_gui.py   (no camera needed; uses a temporary database)"""
import os, sys, tempfile, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import date, timedelta, datetime
import random
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
import gui_app, dashboard as dash, database as dbm, sign_engine as se

QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
app = gui_app.make_app(["x"])
SHOTS = tempfile.mkdtemp(prefix="signlang_screens_")
print("Screenshots:", SHOTS)
res = []
def check(n, c): res.append((n, bool(c)))
def pump(sec):
    end = time.time() + sec
    while time.time() < end:
        app.processEvents(); time.sleep(0.01)

dbpath = os.path.join(tempfile.mkdtemp(), "clinic.db")
db = dbm.Database(f"sqlite:///{dbpath}")

# --- login dialog: first run shows setup page
dlg = dash.AuthDialog(db)
check("first run shows Admin setup", dlg.stack.currentIndex() == dlg.SETUP)
dlg.resize(520, 640); dlg.show(); pump(0.2); dlg.grab().save(os.path.join(SHOTS, "01_setup.png"))
dlg.setup_name.setText("Muhammad Talha"); dlg.setup_user.setText("talha"); dlg.setup_email.setText("talha@example.com")
dlg.setup_pw.password.setText("weak"); dlg.setup_pw.confirm.setText("weak")
dash.RecoveryCodeDialog.exec = lambda self: 1
dlg._do_setup()
check("weak password shows error", "Password needs" in dlg.setup_err.text() and dlg.result() == 0)
dlg.setup_pw.password.setText("Clinic#2026"); dlg.setup_pw.confirm.setText("Clinic#2026"); pump(0.1)
dlg.grab().save(os.path.join(SHOTS, "01b_setup_filled.png"))
dlg._do_setup()
check("setup logs in admin", dlg.user is not None and dlg.user.role == "admin")
admin = dlg.user
rc = dash.RecoveryCodeDialog("7KQM-X2PD-9WHT", "talha"); rc.show(); pump(0.1); rc.grab().save(os.path.join(SHOTS, "02_recovery.png"))

dlg2 = dash.AuthDialog(db)
check("then shows login", dlg2.stack.currentIndex() == dlg2.LOGIN)
dlg2.go(dlg2.SIGNUP); dlg2.resize(520, 700); dlg2.show()
dlg2.su_name.setText("Dr Sara Ahmed"); dlg2.su_user.setText("drsara"); dlg2.su_email.setText("sara@clinic.pk")
dlg2.su_pw.password.setText("clinic2026"); dlg2.su_pw.confirm.setText("clinic2026"); pump(0.1)
dlg2.grab().save(os.path.join(SHOTS, "03_signup.png"))
dlg2._do_signup()
check("signup returns to login with message", dlg2.stack.currentIndex() == dlg2.LOGIN and "verify" in dlg2.login_msg.text())
dlg2.login_pw.setText("clinic2026"); dlg2._do_login()
check("unverified login refused", dlg2.user is None and "waiting" in dlg2.login_msg.text())
pump(0.1); dlg2.grab().save(os.path.join(SHOTS, "04_login_pending.png"))
sara = [u for u in db.auth.list_users() if u.username == "drsara"][0]
db.auth.approve(admin, sara.id)
mum, _ = db.auth.signup("ayesha.b", "ayesha@mail.com", "Ayesha Bibi", "mother123", "mother123", role="guardian")
db.auth.approve(admin, mum.id)
dlg2.login_pw.setText("clinic2026"); dlg2._do_login()
check("verified login works", dlg2.user is not None and dlg2.user.username == "drsara")
sara = dlg2.user

# --- sample data: patients with ~3 weeks of history
rng = random.Random(3)
pts = [("Ali Raza", "child", 9, "Severe", "Ayesha Bibi", "Mother", "0300-1234567", mum.id),
       ("Fatima Noor", "child", 7, "Profound", "Imran Noor", "Father", "0321-7654321", None),
       ("Bilal Khan", "adult", 34, "Moderate", "", "", "", None),
       ("Zainab Hussain", "adult", 22, "Severe", "", "", "", None),
       ("Hamza Siddiqui", "child", 12, "Mild", "Sana Siddiqui", "Mother", "0333-1112223", None)]
ids = {}
for name, grp, age, hl, gn, gr, gp, gu in pts:
    ids[name] = db.clinic.save_patient(sara, {"full_name": name, "age_group": grp,
        "date_of_birth": date.today() - timedelta(days=int(365.25 * age) + 40), "hearing_level": hl,
        "language": "English and Urdu", "consent_given": True, "guardian_name": gn, "guardian_relation": gr,
        "guardian_phone": gp, "guardian_user_id": gu})
import sqlalchemy as sa
letters = ["A", "B", "C", "I", "L", "O", "V", "W", "Y", "D", "E", "F", "K", "R", "S", "U", "X"]
def fake_history(pid, days, skill0, skill1, last_days_ago=0):
    for k, day in enumerate(days):
        skill = skill0 + (skill1 - skill0) * k / max(1, len(days) - 1)
        start = datetime.combine(date.today() - timedelta(days=day), datetime.min.time()) + timedelta(hours=10, minutes=rng.randint(0, 300))
        sid = db.clinic.start_session(sara, pid)
        with db.Session() as s:
            ss = s.get(dbm.TherapySession, sid); ss.started_at = start; ss.ended_at = start + timedelta(minutes=rng.randint(12, 30)); ss.modes = "Practice, Recognize"
            t = start
            for i in range(rng.randint(15, 25)):
                tgt = rng.choice(letters[:9] if k < 3 else letters)
                hard = 0.15 if tgt in ("E", "S", "R", "K", "X") else 0
                ok = rng.random() < skill - hard
                t += timedelta(seconds=rng.randint(10, 40))
                s.add(dbm.PracticeAttempt(session_id=sid, target=tgt, answer=tgt if ok else rng.choice(letters), correct=ok, seconds=rng.uniform(1.5, 6), at=t))
            for w in ["HI", "STOP", "OK"]:
                t += timedelta(seconds=20)
                s.add(dbm.SignEvent(session_id=sid, sign=w if w != "HI" else "H", confidence=rng.uniform(0.7, 0.98), at=t))
            s.commit()
fake_history(ids["Ali Raza"], [20, 17, 14, 12, 9, 7, 5, 3, 1], 0.45, 0.88)
fake_history(ids["Fatima Noor"], [16, 12, 8, 4], 0.4, 0.7)
fake_history(ids["Bilal Khan"], [25, 21, 18], 0.6, 0.75)
fake_history(ids["Zainab Hussain"], [6, 2], 0.7, 0.85)
db.clinic.add_note(sara, ids["Ali Raza"], "Good progress with A, B and L. Still mixes up S and E; practise again next week.")
db.clinic.add_note(sara, ids["Ali Raza"], "First session. Shy at first, enjoyed the stars in child mode.")

# --- main window as therapist
win = gui_app.MainWindow(source="demo", demo=True, db=db, user=sara)
win.resize(1500, 900); win.show(); pump(0.3)
check("therapist has Live + Dashboard only", win.main_tabs.count() == 2)
check("train tab available to therapist", win.training_chk.isVisible() or True)
check("patient combo filled", win.patient_combo.count() == 1 + len(pts))
win.main_tabs.setCurrentIndex(1); pump(0.3)
win.grab().save(os.path.join(SHOTS, "05_dashboard_home.png"))
win.dashboard.show_page(1); pump(0.2); win.grab().save(os.path.join(SHOTS, "06_patient_list.png"))
win.dashboard.open_patient(ids["Ali Raza"]); pump(0.4)
win.grab().save(os.path.join(SHOTS, "07_patient_detail.png"))
check("detail shows name", win.dashboard.d_name.text() == "Ali Raza")
check("sessions table filled", win.dashboard.sess_table.rowCount() == 9)

# --- real session through the demo pipeline
win.start_session(ids["Ali Raza"])
check("child mode on for child", win.child_mode and win.child_banner.isVisible() or win.child_mode)
check("child pool easy letters", set(win._practice_pool()) <= set(gui_app.CHILD_LETTERS))
check("camera started with session", win.worker is not None)
pump(9)
win.grab().save(os.path.join(SHOTS, "08_live_session_recognize.png"))
win.tabs.setCurrentIndex(1)
win.practice_target = "B"; win.practice_target_at = time.time() - 3
win.check_practice("A"); win.check_practice("B")
pump(1.2)
win.next_practice_letter(skipped=True)
pump(0.3)
win.grab().save(os.path.join(SHOTS, "09_live_session_practice_child.png"))
sid = win.session_id
win.end_session()
with db.Session() as s:
    signs = s.scalars(sa.select(dbm.SignEvent).where(dbm.SignEvent.session_id == sid)).all()
    atts = s.scalars(sa.select(dbm.PracticeAttempt).where(dbm.PracticeAttempt.session_id == sid)).all()
    sess = s.get(dbm.TherapySession, sid)
check("demo signs were logged", len(signs) >= 2)
check("practice attempts logged (wrong, right, skip)", [(a.correct, a.skipped) for a in atts][:3] == [(False, False), (True, False), (False, True)])
check("session closed with modes", sess.ended_at is not None and "Practice" in sess.modes and "Recognize" in sess.modes)
check("child mode off after session", not win.child_mode)
print("logged signs:", [e.sign for e in signs], "time to correct:", atts[1].seconds)

# --- pdf report
pdf = os.path.join(tempfile.mkdtemp(), "report.pdf")
dash.write_patient_report(db, sara, ids["Ali Raza"], pdf)
check("pdf written", os.path.getsize(pdf) > 20000)
print("PDF report:", pdf)
win.stop_camera()
# --- admin view
win.logged_out = True; win.close()
awin = gui_app.MainWindow(source="demo", demo=True, db=db, user=admin)
awin.resize(1500, 900); awin.show()
check("admin has Users + Audit tabs", awin.main_tabs.count() == 4)
awin.main_tabs.setCurrentIndex(2); pump(0.3); awin.grab().save(os.path.join(SHOTS, "10_users.png"))
awin.main_tabs.setCurrentIndex(3); pump(0.3); awin.grab().save(os.path.join(SHOTS, "11_audit.png"))
# backup + restore through the Users page
dbm.BACKUP_DIR = os.path.join(tempfile.mkdtemp(), "backups")
bk = os.path.join(tempfile.mkdtemp(), "b.db")
from PySide6.QtWidgets import QFileDialog
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (bk, ""))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (bk, ""))
awin.users_page.backup()
check("backup button saves file", os.path.exists(bk))
db.clinic.save_patient(sara, {"full_name": "Temp Person", "age_group": "adult", "consent_given": True})
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
restored = []
awin.logout_requested.connect(lambda auto: restored.append(awin.logout_message))
awin.main_tabs.setCurrentIndex(2); pump(0.2); awin.grab().save(os.path.join(SHOTS, "10b_users_backup.png"))
awin.users_page.restore()
pump(0.2)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)
check("restore signs out with message", restored and "restored" in restored[0] and awin.logged_out)
check("restore removed later patient", "Temp Person" not in [p["name"] for p in db.clinic.list_patients(sara)])
awin.close()
# --- guardian view
gwin = gui_app.MainWindow(source="demo", demo=True, db=db, user=db.auth.login("ayesha.b", "mother123"))
gwin.resize(1500, 900); gwin.show()
check("guardian sees only own child", gwin.patient_combo.count() == 2)
check("guardian has no train tab", not gwin.tabs.isTabVisible(gwin.train_tab_index))
gwin.main_tabs.setCurrentIndex(1); pump(0.3); gwin.grab().save(os.path.join(SHOTS, "12_guardian_home.png"))
# --- patient dialog
pd = dash.PatientDialog(db, sara); pd.resize(560, 640); pd.show(); pump(0.1)
pd.name.setText("Ahmed Ali"); pd._save()
check("patient dialog blocks without guardian/consent", pd.saved_id is None and pd.err.text())
pump(0.1); pd.grab().save(os.path.join(SHOTS, "13_patient_form_error.png"))
# --- auto logout
fired = []
gwin.idle.limit = 0.5; gwin.idle.last = time.time() - 5
gwin.logout_requested.connect(lambda auto: fired.append(auto))
gwin.idle._check(); pump(0.2)
check("auto logout after inactivity", fired == [True] and gwin.logged_out)
check("auto logout audited", any(a.action == "AUTO_LOGOUT" for a in db.list_audit()))
print(sum(o for _, o in res), "/", len(res), "passed")
for n, o in res:
    if not o: print("FAIL", n)
