"""
Reset a forgotten Admin password, on the computer that holds the database.

Use this only when the Admin has lost BOTH the password and the recovery code (otherwise use
"Forgot password" in the app). Whoever can run this file can already open the database, so it
needs no old password, but it does record the reset in the audit log.

    python reset_admin_password.py               # database next to the code (data/clinic.db)
    python reset_admin_password.py --installed   # installed program (AppData\\SignLanguageRecognition)

It backs up the database first, sets the new password, unlocks the account, signs out every
"remember me" device, and prints a NEW recovery code. Write that code down.
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys

from sqlalchemy import select

import database as dbm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--installed", action="store_true", help="use the installed program's database")
    ap.add_argument("--db", help="path to a clinic.db file")
    args = ap.parse_args()

    path = args.db or (os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
                                    "SignLanguageRecognition", "data", "clinic.db") if args.installed else dbm.DB_PATH)
    if not os.path.exists(path):
        sys.exit(f"No database found at:\n  {path}\nTry --installed, or --db <path to clinic.db>.")

    db = dbm.Database(f"sqlite:///{path}")
    with db.Session() as s:
        admins = s.scalars(select(dbm.User).where(dbm.User.role == "admin")).all()
    if not admins:
        sys.exit("This database has no Admin account.")

    print(f"Database: {path}\n\nAdmin accounts:")
    for i, u in enumerate(admins, 1):
        state = "active" if u.is_active else "deactivated"
        print(f"  {i}. {u.username}  ({u.full_name}, {u.email}, {state})")
    pick = input(f"\nWhich one? [1-{len(admins)}]: ").strip() or "1"
    if not pick.isdigit() or not 1 <= int(pick) <= len(admins):
        sys.exit("Cancelled.")
    user = admins[int(pick) - 1]

    while True:
        new = getpass.getpass(f"New password for {user.username}: ")
        confirm = getpass.getpass("Type it again: ")
        try:
            dbm.validate_password(new, confirm, user.username)
            break
        except dbm.ValidationError as exc:
            print(f"  {exc}\n")

    backup = db.auto_backup()
    if backup:
        print(f"\nBackup saved: {backup}")

    code = dbm.new_recovery_code()
    with db.Session() as s:
        u = s.get(dbm.User, user.id)
        u.password_hash = dbm.hash_secret(new)
        u.recovery_hash = dbm.hash_secret(code)
        u.failed_logins, u.locked_until, u.must_change_password = 0, None, False
        u.is_active, u.is_approved = True, True
        db.auth._revoke_all(s, u.id)
        db.audit(s, u, "ADMIN_PASSWORD_RESET", "user", u.id, "reset on this computer with reset_admin_password.py")
        s.commit()

    print(f"\nDone. {user.username} can sign in with the new password.")
    print(f"NEW recovery code (write it down, it is shown only once):  {code}")


if __name__ == "__main__":
    main()
