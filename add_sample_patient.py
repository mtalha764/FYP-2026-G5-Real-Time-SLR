"""Add a sample therapist, Dr Sara Ahmed, and a sample patient, Ali Raza, with three weeks of history.

Use it to show the Dashboard in a demo: the patient gets 6 sessions, practice answers that
improve over time, typed signs and therapist notes, so every chart and table has data.

    python add_sample_patient.py              # the database used when running from PyCharm
    python add_sample_patient.py --installed  # the database of the installed app
    python add_sample_patient.py --both       # both of them
    add --replace to delete an existing Ali Raza and add him again

Dr Sara (therapist, password clinic2026) is created and approved if she doesn't exist yet.
Ali Raza's sessions and notes alternate between the first Admin and Dr Sara, and every note
says "Sample data". To remove him later, open his page in the Dashboard and press Delete.
"""
import argparse
import os
import random
from datetime import date, datetime, timedelta

from sqlalchemy import select

import database as dbm

# ---- the sample patient (change these if you like) -------------------------------------
PATIENT = {
    "full_name": "Ali Raza",
    "age_group": "child",
    "date_of_birth": date(2016, 4, 12),        # 10 years old
    "hearing_level": "Severe",
    "language": "English and Urdu",
    "consent_given": True,
    "guardian_name": "Muhammad Raza",
    "guardian_relation": "Father",
    "guardian_phone": "03001234567",
}
THERAPIST = {"full_name": "Dr Sara Ahmed", "username": "drsara", "email": "sara@clinic.pk",
             "password": "clinic2026"}
# (days ago, minutes long, share of practice answers correct)
SESSIONS = [(20, 18, 0.45), (17, 22, 0.55), (13, 20, 0.62), (10, 25, 0.70), (6, 24, 0.78), (2, 26, 0.86)]
EASY = ["A", "B", "C", "I", "L", "O", "V", "W", "Y"]          # child-mode letters
MORE = ["D", "E", "F", "K", "R", "U"]                          # added from the 4th session
WORDS = ["HELLO", "A", "L", "I", "B", "O", "Y", "SPACE"]
NOTES = [
    (20, "Sample data. First session: comfortable with the camera. Started with the easy child-mode letters; needs prompting."),
    (13, "Sample data. Steady progress on the easy letters. Sometimes confuses V and W; practised the difference slowly."),
    (6, "Sample data. Added D, E, F, K, R and U. Attention good for 20+ minutes. Father practising at home."),
    (2, "Sample data. 85% correct today. Next: introduce HELLO and short words using SPACE."),
]


def find_user(s, username):
    return s.scalar(select(dbm.User).where(dbm.User.username == username))


def get_dr_sara(db, admin):
    """Return Dr Sara's account, creating and approving it if it doesn't exist yet."""
    with db.Session() as s:
        sara = find_user(s, THERAPIST["username"])
        if sara is not None:
            s.expunge(sara)
    if sara is None:
        sara, code = db.auth.signup(THERAPIST["username"], THERAPIST["email"], THERAPIST["full_name"],
                                    THERAPIST["password"], THERAPIST["password"], role="therapist")
        print(f"  Created therapist {THERAPIST['full_name']}  (username {THERAPIST['username']}, "
              f"password {THERAPIST['password']}, recovery code {code})")
    if not sara.is_approved:
        db.auth.approve(admin, sara.id)
        print(f"  Approved {THERAPIST['full_name']}")
    return sara


def add_to(path: str, replace: bool) -> None:
    print(f"\nDatabase: {path}")
    if not os.path.exists(path):
        print("  No database here yet: open this version of the app once and create the Admin account. Skipped.")
        return
    db = dbm.Database(f"sqlite:///{path}")
    clinic = db.clinic

    with db.Session() as s:
        admin = s.scalar(select(dbm.User).where(dbm.User.role == "admin", dbm.User.is_active.is_(True))
                         .order_by(dbm.User.id))
        if admin is None:
            print("  No active Admin account: open the app and create one first. Skipped.")
            return
        s.expunge(admin)
        existing = s.scalar(select(dbm.Patient.id).where(dbm.Patient.full_name == PATIENT["full_name"]))

    db.auto_backup()   # a safety copy before changing anything
    if existing:
        if not replace:
            print(f"  \"{PATIENT['full_name']}\" already exists. Add --replace to delete and re-create him. Skipped.")
            return
        clinic.delete_patient(admin, existing)
        print(f"  Deleted the old \"{PATIENT['full_name']}\"")

    sara = get_dr_sara(db, admin)
    staff = [admin, sara]          # sessions and notes alternate between the two
    patient_id = clinic.save_patient(admin, PATIENT)   # same checks as the New patient form
    rng = random.Random(7)
    today = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)

    with db.Session() as s:
        for n, (days_ago, minutes, skill) in enumerate(SESSIONS):
            start = today - timedelta(days=days_ago) + timedelta(minutes=rng.randint(0, 120))
            sess = dbm.TherapySession(patient_id=patient_id, user_id=staff[n % 2].id, started_at=start,
                                      ended_at=start + timedelta(minutes=minutes), modes="Recognize, Practice")
            s.add(sess)
            s.flush()
            pool = EASY + (MORE if n >= 3 else [])
            t = start + timedelta(minutes=2)
            count = 24 + 2 * n
            results = [i < round(skill * count) for i in range(count)]   # exactly this share correct
            rng.shuffle(results)
            for correct in results:                           # practice answers
                target = rng.choice(pool)
                answer = target if correct else rng.choice([l for l in pool if l != target])
                secs = round(rng.uniform(2.5, 7.0) * (1.3 - skill / 2), 1)
                s.add(dbm.PracticeAttempt(session_id=sess.id, target=target, answer=answer, correct=correct,
                                          seconds=secs, at=t))
                t += timedelta(seconds=secs + 8)
            for _ in range(10 + 3 * n):                       # signs typed in the Recognize tab
                s.add(dbm.SignEvent(session_id=sess.id, sign=rng.choice(WORDS if n >= 4 else EASY),
                                    confidence=round(rng.uniform(0.72, 0.99), 2), at=t))
                t += timedelta(seconds=rng.randint(4, 12))
        for k, (days_ago, text) in enumerate(NOTES):
            s.add(dbm.Note(patient_id=patient_id, user_id=staff[k % 2].id, text=text,
                           created_at=today - timedelta(days=days_ago) + timedelta(hours=1)))
        db.audit(s, admin, "SAMPLE_DATA", "patient", patient_id, "6 sample sessions added by add_sample_patient.py")
        s.commit()

    stats = clinic.patient_stats(admin, patient_id)
    print(f"  Added \"{PATIENT['full_name']}\": {stats['sessions']} sessions "
          f"({admin.full_name} and {sara.full_name}), {len(NOTES)} notes, "
          f"practice accuracy {stats['accuracy']:.0%}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Add Dr Sara and the sample patient Ali Raza with example history.")
    ap.add_argument("--installed", action="store_true", help="only the installed app's database")
    ap.add_argument("--both", action="store_true", help="the PyCharm database AND the installed app's database")
    ap.add_argument("--replace", action="store_true", help="delete an existing Ali Raza first and add him again")
    args = ap.parse_args()

    installed = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
                             "SignLanguageRecognition", "data", "clinic.db")
    paths = [installed] if args.installed else [dbm.DB_PATH, installed] if args.both else [dbm.DB_PATH]
    for path in paths:
        add_to(path, args.replace)
    print("\nOpen the app, sign in, and go to Dashboard -> Patients -> Ali Raza.")


if __name__ == "__main__":
    main()
