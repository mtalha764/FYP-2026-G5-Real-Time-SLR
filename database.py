"""
Database layer: user accounts, patients and their history.

Uses SQLite (one file, nothing to install) through SQLAlchemy, so the same code also runs on
PostgreSQL: set the environment variable SIGNLANG_DATABASE_URL, e.g.
    postgresql+psycopg://user:password@localhost/signlang
and install a driver (pip install "psycopg[binary]").

No video or images are ever stored here: only sign names, scores, times and notes.
Developed by Muhammad Talha.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import string
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from sqlalchemy import (Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, create_engine,
                        event, func, or_, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

import sign_engine as se

DB_PATH = os.path.join(se.DATA_DIR, "clinic.db")
BACKUP_DIR = os.path.join(se.DATA_DIR, "backups")
AUTO_BACKUPS_KEPT = 7
REQUIRED_TABLES = {"users", "patients", "guardians", "sessions", "sign_events", "practice_attempts", "notes",
                   "audit_log", "auth_tokens"}

ROLES = ("admin", "therapist", "guardian")
ROLE_NAMES = {"admin": "Admin", "therapist": "Therapist / Doctor / Teacher", "guardian": "Guardian"}
AGE_GROUPS = ("child", "adult")
HEARING_LEVELS = ("Not known", "Mild", "Moderate", "Severe", "Profound")
LANGUAGES = ("English", "Urdu", "English and Urdu")

MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 5
REMEMBER_DAYS = 30
AUTO_LOGOUT_MINUTES = 10
NOT_SEEN_DAYS = 14
MASTERED_ACCURACY, MASTERED_MIN_TRIES = 0.8, 5

# What each role may do. Patients themselves don't log in: staff pick them from a list.
PERMISSIONS = {
    "admin": {"manage_users", "view_audit", "train", "manage_patients", "delete_patient", "view_all_patients",
              "run_session", "add_note", "export"},
    "therapist": {"train", "manage_patients", "view_all_patients", "run_session", "add_note", "export"},
    "guardian": {"run_session", "export"},   # only for their own children
}


def can(user, action: str) -> bool:
    return user is not None and action in PERMISSIONS.get(user.role, set())


def now() -> datetime:
    return datetime.now().replace(microsecond=0)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(60))
    role: Mapped[str] = mapped_column(String(12), default="therapist")
    password_hash: Mapped[str] = mapped_column(String(200))
    recovery_hash: Mapped[str] = mapped_column(String(200))
    is_approved: Mapped[bool] = mapped_column(Boolean, default=False)   # admin has verified the account
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    failed_logins: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    approved_by_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)

    @property
    def role_name(self) -> str:
        return ROLE_NAMES.get(self.role, self.role)


class AuthToken(Base):
    """'Remember me' tokens. Only a hash is stored, so a copied database can't be used to log in."""
    __tablename__ = "auth_tokens"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    expires_at: Mapped[datetime] = mapped_column(DateTime)


class Guardian(Base):
    __tablename__ = "guardians"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(60))
    relation: Mapped[str] = mapped_column(String(30), default="")
    phone: Mapped[str] = mapped_column(String(20), default="")
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(60), index=True)
    age_group: Mapped[str] = mapped_column(String(8))
    date_of_birth: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    hearing_level: Mapped[str] = mapped_column(String(20), default="Not known")
    language: Mapped[str] = mapped_column(String(20), default="English")
    consent_given: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    guardian_id: Mapped[Optional[int]] = mapped_column(ForeignKey("guardians.id", ondelete="SET NULL"), nullable=True)
    created_by_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now, onupdate=now)


class TherapySession(Base):
    __tablename__ = "sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    modes: Mapped[str] = mapped_column(String(60), default="")   # e.g. "Recognize, Practice"


class SignEvent(Base):
    """One sign typed during a session (Recognize tab)."""
    __tablename__ = "sign_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    sign: Mapped[str] = mapped_column(String(24))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    at: Mapped[datetime] = mapped_column(DateTime, default=now)


class PracticeAttempt(Base):
    """One answer in the Practice tab: the target, what was signed, right or wrong, how long it took."""
    __tablename__ = "practice_attempts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    target: Mapped[str] = mapped_column(String(24))
    answer: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    correct: Mapped[bool] = mapped_column(Boolean, default=False)
    skipped: Mapped[bool] = mapped_column(Boolean, default=False)
    seconds: Mapped[float] = mapped_column(Float, default=0.0)
    at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Note(Base):
    __tablename__ = "notes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    session_id: Mapped[Optional[int]] = mapped_column(ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class AuditLog(Base):
    """Who did what and when. Kept even if the user or patient is later deleted."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    username: Mapped[str] = mapped_column(String(20), default="")
    action: Mapped[str] = mapped_column(String(30), index=True)
    entity: Mapped[str] = mapped_column(String(20), default="")
    entity_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detail: Mapped[str] = mapped_column(String(300), default="")
    at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class ValidationError(ValueError):
    def __init__(self, message: str, field: str = ""):
        super().__init__(message)
        self.field = field


class AuthError(Exception):
    pass


USERNAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]{2,19}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'\-]{1,59}$")
PHONE_RE = re.compile(r"^\+?[0-9][0-9 \-]{8,18}[0-9]$")


def validate_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise ValidationError("Username: 3–20 characters, start with a letter, then letters, numbers, _ or .",
                              "username")
    return username


def validate_email(email: str) -> str:
    email = (email or "").strip().lower()
    if len(email) > 120 or not EMAIL_RE.match(email):
        raise ValidationError("Please enter a valid email address, e.g. name@example.com.", "email")
    return email


def validate_name(name: str, field: str = "full_name", what: str = "Full name") -> str:
    name = " ".join((name or "").split())
    if not NAME_RE.match(name):
        raise ValidationError(f"{what}: 2–60 letters (spaces, dots, apostrophes and hyphens allowed).", field)
    return name


def validate_phone(phone: str, required: bool = False) -> str:
    phone = (phone or "").strip()
    if not phone and not required:
        return ""
    digits = re.sub(r"\D", "", phone)
    if not PHONE_RE.match(phone) or not 10 <= len(digits) <= 15:
        raise ValidationError("Phone: 10–15 digits, e.g. 0300-1234567 or +92 300 1234567.", "phone")
    return phone


def password_problems(password: str, username: str = "") -> List[str]:
    problems = []
    if len(password or "") < 8:
        problems.append("at least 8 characters")
    if len(password or "") > 128:
        problems.append("at most 128 characters")
    if not re.search(r"[A-Za-z]", password or ""):
        problems.append("a letter")
    if not re.search(r"[0-9]", password or ""):
        problems.append("a number")
    if username and password and password.lower() == username.lower():
        problems.append("something different from the username")
    return problems


def validate_password(password: str, confirm: str, username: str = "") -> str:
    problems = password_problems(password, username)
    if problems:
        raise ValidationError("Password needs " + ", ".join(problems) + ".", "password")
    if password != confirm:
        raise ValidationError("The two passwords don't match.", "confirm")
    return password


def password_strength(password: str) -> Tuple[int, str]:
    """0–4 score and a word, for the strength meter on the sign-up form."""
    if not password:
        return 0, ""
    score = 0
    score += len(password) >= 8
    score += len(password) >= 12
    score += bool(re.search(r"[a-z]", password) and re.search(r"[A-Z]", password))
    score += bool(re.search(r"[0-9]", password))
    score += bool(re.search(r"[^A-Za-z0-9]", password))
    score = min(4, score)
    return score, ["Very weak", "Weak", "Fair", "Good", "Strong"][score]


# ---------------------------------------------------------------------------
# Password hashing (scrypt from Python's standard library: slow on purpose, salted)
# ---------------------------------------------------------------------------
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1


def hash_secret(secret: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(secret.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_secret(secret: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        test = hashlib.scrypt(secret.encode("utf-8"), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                              dklen=len(bytes.fromhex(digest)))
        return hmac.compare_digest(test.hex(), digest)
    except (ValueError, TypeError):
        return False


def new_recovery_code() -> str:
    """e.g. 7KQM-X2PD-9WHT: shown once at sign-up, lets the user reset a forgotten password offline."""
    alphabet = "".join(c for c in string.ascii_uppercase + string.digits if c not in "O0I1L")
    raw = "".join(secrets.choice(alphabet) for _ in range(12))
    return "-".join(raw[i:i + 4] for i in range(0, 12, 4))


def _normalise_code(code: str) -> str:
    raw = re.sub(r"[^A-Za-z0-9]", "", code or "").upper()
    return "-".join(raw[i:i + 4] for i in range(0, len(raw), 4))


def new_temporary_password() -> str:
    alphabet = string.ascii_letters + string.digits
    while True:
        pw = "".join(secrets.choice(alphabet) for _ in range(10))
        if not password_problems(pw):
            return pw


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
class Database:
    def __init__(self, url: Optional[str] = None):
        if url is None:
            url = os.environ.get("SIGNLANG_DATABASE_URL") or f"sqlite:///{DB_PATH}"
        if url.startswith("sqlite:///") and url != "sqlite:///:memory:":
            os.makedirs(os.path.dirname(os.path.abspath(url[len("sqlite:///"):])), exist_ok=True)
        self.url = url
        self.engine = create_engine(url)
        if url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _sqlite_pragmas(dbapi_conn, _record):
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")   # makes 'delete patient' remove their history too
                cur.close()
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        self.auth = AuthService(self)
        self.clinic = ClinicService(self)

    @property
    def location(self) -> str:
        return self.url[len("sqlite:///"):] if self.url.startswith("sqlite:///") else self.url.split("@")[-1]

    def audit(self, s, user, action: str, entity: str = "", entity_id: Optional[int] = None, detail: str = "",
              username: str = "") -> None:
        s.add(AuditLog(user_id=getattr(user, "id", None), username=username or getattr(user, "username", ""),
                       action=action, entity=entity, entity_id=entity_id, detail=detail[:300]))

    # ----- backup and restore (SQLite) -----
    @property
    def is_sqlite_file(self) -> bool:
        return self.url.startswith("sqlite:///") and self.url != "sqlite:///:memory:"

    def _copy_to(self, path: str) -> None:
        """Consistent copy using SQLite's online backup, safe while the app is running."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".part"
        if os.path.exists(tmp):
            os.remove(tmp)
        raw = self.engine.raw_connection()
        try:
            dest = sqlite3.connect(tmp)
            try:
                raw.driver_connection.backup(dest)
            finally:
                dest.close()
        finally:
            raw.close()
        os.replace(tmp, path)

    def backup(self, user: "User", path: str) -> Dict[str, int]:
        if not can(user, "manage_users"):
            raise AuthError("Only an Admin can back up the database.")
        if not self.is_sqlite_file:
            raise AuthError("Backups from the app work with SQLite. For PostgreSQL use pg_dump.")
        self._copy_to(path)
        info = inspect_backup(path)
        with self.Session() as s:
            self.audit(s, user, "BACKUP", "database", None,
                       f"{os.path.basename(path)}: {info['patients']} patients, {info['sessions']} sessions")
            s.commit()
        return info

    def auto_backup(self, keep: int = AUTO_BACKUPS_KEPT) -> Optional[str]:
        """One automatic backup per day in data/backups; only the newest `keep` are kept."""
        if not self.is_sqlite_file or not self.auth.has_users():
            return None
        os.makedirs(BACKUP_DIR, exist_ok=True)
        path = os.path.join(BACKUP_DIR, f"auto_{date.today():%Y-%m-%d}.db")
        made = None
        if not os.path.exists(path):
            self._copy_to(path)
            made = path
        autos = sorted(f for f in os.listdir(BACKUP_DIR) if f.startswith("auto_") and f.endswith(".db"))
        for old in autos[:-keep]:
            try:
                os.remove(os.path.join(BACKUP_DIR, old))
            except OSError:
                pass
        return made

    def restore(self, user: "User", path: str) -> Dict[str, int]:
        """Replaces the current data with a backup. The current data is saved first, so a restore can be undone.
        Everyone must sign in again afterwards."""
        if not can(user, "manage_users"):
            raise AuthError("Only an Admin can restore the database.")
        if not self.is_sqlite_file:
            raise AuthError("Restore from the app works with SQLite. For PostgreSQL use pg_restore.")
        info = inspect_backup(path)   # raises ValidationError if it isn't a valid backup
        safety = os.path.join(BACKUP_DIR, f"before_restore_{now():%Y-%m-%d_%H%M%S}.db")
        self._copy_to(safety)
        live = self.location
        self.engine.dispose()
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        dest = sqlite3.connect(live)
        try:
            src.backup(dest)
        finally:
            src.close()
            dest.close()
        with self.Session() as s:
            self.audit(s, None, "RESTORE", "database", None,
                       f"from {os.path.basename(path)} by {user.username}; previous data saved as {os.path.basename(safety)}",
                       username=user.username)
            s.commit()
        info["safety_copy"] = safety
        return info

    def list_audit(self, search: str = "", limit: int = 500) -> List[AuditLog]:
        with self.Session() as s:
            q = select(AuditLog).order_by(AuditLog.at.desc(), AuditLog.id.desc()).limit(limit)
            if search:
                like = f"%{search}%"
                q = q.where(or_(AuditLog.username.ilike(like), AuditLog.action.ilike(like),
                                AuditLog.detail.ilike(like), AuditLog.entity.ilike(like)))
            return list(s.scalars(q))


def inspect_backup(path: str) -> Dict:
    """Checks that a file is a healthy backup of this app's database and counts what is in it."""
    if not os.path.isfile(path):
        raise ValidationError("That backup file doesn't exist.")
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not REQUIRED_TABLES <= tables:
                raise ValidationError("This file is not a backup of the Sign Language Recognition database.")
            if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValidationError("This backup file is damaged.")
            count = lambda t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            admins = con.execute("SELECT COUNT(*) FROM users WHERE role='admin' AND is_active=1 AND is_approved=1").fetchone()[0]
            if admins == 0:
                raise ValidationError("This backup has no active Admin account, so nobody could manage it.")
            last = con.execute("SELECT MAX(at) FROM audit_log").fetchone()[0]
            return {"users": count("users"), "patients": count("patients"), "sessions": count("sessions"),
                    "notes": count("notes"), "last_activity": str(last or "")[:16],
                    "size_kb": max(1, os.path.getsize(path) // 1024)}
        finally:
            con.close()
    except sqlite3.DatabaseError:
        raise ValidationError("This file is not a valid database backup.")


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------
class AuthService:
    def __init__(self, db: Database):
        self.db = db

    def has_users(self) -> bool:
        with self.db.Session() as s:
            return s.scalar(select(func.count(User.id))) > 0

    def get(self, user_id: int) -> Optional[User]:
        with self.db.Session() as s:
            return s.get(User, user_id)

    # ----- sign up -----
    def signup(self, username: str, email: str, full_name: str, password: str, confirm: str,
               role: str = "therapist") -> Tuple[User, str]:
        """Creates an account and returns (user, recovery code). The very first account becomes the Admin and
        is approved straight away; every later account waits until an Admin approves it."""
        username = validate_username(username)
        email = validate_email(email)
        full_name = validate_name(full_name)
        validate_password(password, confirm, username)
        with self.db.Session() as s:
            first = s.scalar(select(func.count(User.id))) == 0
            if first:
                role = "admin"
            elif role not in ("therapist", "guardian"):
                raise ValidationError("Choose Therapist or Guardian.", "role")
            if s.scalar(select(User).where(func.lower(User.username) == username.lower())):
                raise ValidationError("That username is already taken.", "username")
            if s.scalar(select(User).where(User.email == email)):
                raise ValidationError("An account with that email already exists.", "email")
            code = new_recovery_code()
            user = User(username=username, email=email, full_name=full_name, role=role,
                        password_hash=hash_secret(password), recovery_hash=hash_secret(code),
                        is_approved=first, is_active=True)
            s.add(user)
            s.flush()
            self.db.audit(s, user, "SIGNUP", "user", user.id,
                          f"{ROLE_NAMES[role]}" + (" (first account, made Admin)" if first else ", waiting for approval"))
            s.commit()
            return user, code

    # ----- log in -----
    def login(self, login: str, password: str) -> User:
        login = (login or "").strip()
        if not login or not password:
            raise AuthError("Enter your username (or email) and password.")
        with self.db.Session() as s:
            user = s.scalar(select(User).where(or_(func.lower(User.username) == login.lower(),
                                                   User.email == login.lower())))
            t = now()
            if user is None:
                self.db.audit(s, None, "LOGIN_FAILED", "user", None, f"unknown user '{login[:40]}'", username=login[:20])
                s.commit()
                raise AuthError("Wrong username or password.")
            if user.locked_until and user.locked_until > t:
                minutes = max(1, int((user.locked_until - t).total_seconds() // 60) + 1)
                raise AuthError(f"Too many wrong passwords. Try again in {minutes} minute(s), "
                                "or ask an Admin to unlock your account.")
            if not verify_secret(password, user.password_hash):
                user.failed_logins += 1
                detail = f"wrong password ({user.failed_logins}/{MAX_FAILED_LOGINS})"
                if user.failed_logins >= MAX_FAILED_LOGINS:
                    user.locked_until = t + timedelta(minutes=LOCK_MINUTES)
                    user.failed_logins = 0
                    detail += f", locked for {LOCK_MINUTES} min"
                self.db.audit(s, user, "LOGIN_FAILED", "user", user.id, detail)
                s.commit()
                left = MAX_FAILED_LOGINS - user.failed_logins
                if user.locked_until and user.locked_until > t:
                    raise AuthError(f"Too many wrong passwords. Your account is locked for {LOCK_MINUTES} minutes.")
                raise AuthError(f"Wrong username or password. {left} attempt(s) left before the account locks.")
            if not user.is_active:
                raise AuthError("This account has been deactivated. Please contact the Admin.")
            if not user.is_approved:
                raise AuthError("Your account is waiting for an Admin to verify it. Please try again later.")
            user.failed_logins = 0
            user.locked_until = None
            user.last_login_at = t
            self.db.audit(s, user, "LOGIN", "user", user.id)
            s.commit()
            return user

    def logout(self, user: User, auto: bool = False) -> None:
        with self.db.Session() as s:
            self.db.audit(s, user, "AUTO_LOGOUT" if auto else "LOGOUT", "user", user.id,
                          f"no activity for {AUTO_LOGOUT_MINUTES} minutes" if auto else "")
            s.commit()

    # ----- remember me -----
    def create_token(self, user: User) -> str:
        token = secrets.token_urlsafe(32)
        with self.db.Session() as s:
            s.add(AuthToken(user_id=user.id, token_hash=_token_hash(token),
                            expires_at=now() + timedelta(days=REMEMBER_DAYS)))
            s.commit()
        return token

    def login_with_token(self, token: str) -> Optional[User]:
        if not token:
            return None
        with self.db.Session() as s:
            row = s.scalar(select(AuthToken).where(AuthToken.token_hash == _token_hash(token)))
            if row is None or row.expires_at < now():
                return None
            user = s.get(User, row.user_id)
            if user is None or not user.is_active or not user.is_approved or user.must_change_password:
                return None
            user.last_login_at = now()
            self.db.audit(s, user, "LOGIN", "user", user.id, "remembered on this PC")
            s.commit()
            return user

    def revoke_token(self, token: str) -> None:
        if token:
            with self.db.Session() as s:
                row = s.scalar(select(AuthToken).where(AuthToken.token_hash == _token_hash(token)))
                if row:
                    s.delete(row)
                    s.commit()

    def _revoke_all(self, s, user_id: int) -> None:
        for row in s.scalars(select(AuthToken).where(AuthToken.user_id == user_id)):
            s.delete(row)

    # ----- passwords -----
    def change_password(self, user_id: int, old: str, new: str, confirm: str) -> None:
        with self.db.Session() as s:
            user = s.get(User, user_id)
            if user is None or not verify_secret(old, user.password_hash):
                raise ValidationError("Your current password is not correct.", "old")
            validate_password(new, confirm, user.username)
            if verify_secret(new, user.password_hash):
                raise ValidationError("The new password must be different from the current one.", "password")
            user.password_hash = hash_secret(new)
            user.must_change_password = False
            self._revoke_all(s, user.id)
            self.db.audit(s, user, "CHANGE_PASSWORD", "user", user.id)
            s.commit()

    def reset_with_recovery(self, login: str, code: str, new: str, confirm: str) -> str:
        """Forgot password: username + recovery code -> new password. Returns a NEW recovery code."""
        with self.db.Session() as s:
            user = s.scalar(select(User).where(or_(func.lower(User.username) == (login or "").strip().lower(),
                                                   User.email == (login or "").strip().lower())))
            if user is None or not verify_secret(_normalise_code(code), user.recovery_hash):
                self.db.audit(s, user, "RECOVERY_FAILED", "user", getattr(user, "id", None),
                              username=(login or "")[:20])
                s.commit()
                raise ValidationError("The username or recovery code is not correct.", "code")
            validate_password(new, confirm, user.username)
            code_new = new_recovery_code()
            user.password_hash = hash_secret(new)
            user.recovery_hash = hash_secret(code_new)
            user.failed_logins, user.locked_until, user.must_change_password = 0, None, False
            self._revoke_all(s, user.id)
            self.db.audit(s, user, "RECOVERY_RESET", "user", user.id, "password reset with recovery code")
            s.commit()
            return code_new

    def new_recovery_code_for(self, user_id: int, password: str) -> str:
        with self.db.Session() as s:
            user = s.get(User, user_id)
            if user is None or not verify_secret(password, user.password_hash):
                raise ValidationError("Your password is not correct.", "password")
            code = new_recovery_code()
            user.recovery_hash = hash_secret(code)
            self.db.audit(s, user, "NEW_RECOVERY_CODE", "user", user.id)
            s.commit()
            return code

    # ----- admin -----
    def list_users(self, role: Optional[str] = None, only_ready: bool = False) -> List[User]:
        with self.db.Session() as s:
            q = select(User).order_by(User.is_approved, User.full_name)
            if role:
                q = q.where(User.role == role)
            if only_ready:
                q = q.where(User.is_active.is_(True), User.is_approved.is_(True))
            return list(s.scalars(q))

    def _admin_action(self, admin: User, user_id: int):
        if not can(admin, "manage_users"):
            raise AuthError("Only an Admin can do this.")
        s = self.db.Session()
        user = s.get(User, user_id)
        if user is None:
            s.close()
            raise AuthError("User not found.")
        return s, user

    def _active_admins(self, s) -> int:
        return s.scalar(select(func.count(User.id)).where(User.role == "admin", User.is_active.is_(True),
                                                           User.is_approved.is_(True)))

    def approve(self, admin: User, user_id: int) -> None:
        s, user = self._admin_action(admin, user_id)
        with s:
            user.is_approved, user.approved_by_id = True, admin.id
            self.db.audit(s, admin, "APPROVE_USER", "user", user.id, f"{user.username} ({user.role_name})")
            s.commit()

    def set_role(self, admin: User, user_id: int, role: str) -> None:
        if role not in ROLES:
            raise ValidationError("Unknown role.")
        s, user = self._admin_action(admin, user_id)
        with s:
            if user.role == "admin" and role != "admin" and self._active_admins(s) <= 1:
                raise AuthError("There must always be at least one Admin.")
            old, user.role = user.role, role
            self.db.audit(s, admin, "ROLE_CHANGE", "user", user.id, f"{user.username}: {old} -> {role}")
            s.commit()

    def set_active(self, admin: User, user_id: int, active: bool) -> None:
        s, user = self._admin_action(admin, user_id)
        with s:
            if not active and user.id == admin.id:
                raise AuthError("You can't deactivate your own account.")
            if not active and user.role == "admin" and self._active_admins(s) <= 1:
                raise AuthError("There must always be at least one Admin.")
            user.is_active = active
            if not active:
                self._revoke_all(s, user.id)
            self.db.audit(s, admin, "ACTIVATE_USER" if active else "DEACTIVATE_USER", "user", user.id, user.username)
            s.commit()

    def unlock(self, admin: User, user_id: int) -> None:
        s, user = self._admin_action(admin, user_id)
        with s:
            user.locked_until, user.failed_logins = None, 0
            self.db.audit(s, admin, "UNLOCK_USER", "user", user.id, user.username)
            s.commit()

    def admin_reset_password(self, admin: User, user_id: int) -> str:
        """Gives the user a temporary password that must be changed at the next login."""
        s, user = self._admin_action(admin, user_id)
        with s:
            temp = new_temporary_password()
            user.password_hash = hash_secret(temp)
            user.must_change_password = True
            user.locked_until, user.failed_logins = None, 0
            self._revoke_all(s, user.id)
            self.db.audit(s, admin, "RESET_PASSWORD", "user", user.id, f"temporary password for {user.username}")
            s.commit()
            return temp


# ---------------------------------------------------------------------------
# Patients, sessions, history
# ---------------------------------------------------------------------------
def age_from_dob(dob: Optional[date], today: Optional[date] = None) -> Optional[int]:
    if dob is None:
        return None
    today = today or date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def _accuracy(correct: int, total: int) -> Optional[float]:
    return correct / total if total else None


class ClinicService:
    def __init__(self, db: Database):
        self.db = db

    # ----- access -----
    def _visible(self, s, user: User):
        """Patients this user may see: everyone for staff, only their own children for a guardian."""
        q = select(Patient)
        if not can(user, "view_all_patients"):
            q = q.join(Guardian, Patient.guardian_id == Guardian.id).where(Guardian.user_id == user.id)
        return q

    def _check(self, s, user: User, patient_id: int) -> Patient:
        p = s.scalar(self._visible(s, user).where(Patient.id == patient_id))
        if p is None:
            raise AuthError("You don't have access to this patient.")
        return p

    # ----- patients -----
    def list_patients(self, user: User, search: str = "", age_group: Optional[str] = None) -> List[Dict]:
        with self.db.Session() as s:
            q = self._visible(s, user).order_by(Patient.full_name)
            if search:
                q = q.where(Patient.full_name.ilike(f"%{search.strip()}%"))
            if age_group in AGE_GROUPS:
                q = q.where(Patient.age_group == age_group)
            patients = list(s.scalars(q))
            ids = [p.id for p in patients]
            last, count = {}, defaultdict(int)
            correct, total = defaultdict(int), defaultdict(int)
            if ids:
                for pid, started in s.execute(select(TherapySession.patient_id, TherapySession.started_at)
                                              .where(TherapySession.patient_id.in_(ids))):
                    count[pid] += 1
                    last[pid] = max(last.get(pid, started), started)
                for pid, ok in s.execute(select(TherapySession.patient_id, PracticeAttempt.correct)
                                         .join(PracticeAttempt, PracticeAttempt.session_id == TherapySession.id)
                                         .where(TherapySession.patient_id.in_(ids), PracticeAttempt.skipped.is_(False))):
                    total[pid] += 1
                    correct[pid] += bool(ok)
            return [{"id": p.id, "name": p.full_name, "age_group": p.age_group, "age": age_from_dob(p.date_of_birth),
                     "hearing_level": p.hearing_level, "last_visit": last.get(p.id), "sessions": count[p.id],
                     "accuracy": _accuracy(correct[p.id], total[p.id])} for p in patients]

    def get_patient(self, user: User, patient_id: int, log_view: bool = False) -> Dict:
        with self.db.Session() as s:
            p = self._check(s, user, patient_id)
            g = s.get(Guardian, p.guardian_id) if p.guardian_id else None
            if log_view:
                self.db.audit(s, user, "PATIENT_VIEW", "patient", p.id, p.full_name)
                s.commit()
            return {"id": p.id, "full_name": p.full_name, "age_group": p.age_group, "date_of_birth": p.date_of_birth,
                    "age": age_from_dob(p.date_of_birth), "hearing_level": p.hearing_level, "language": p.language,
                    "consent_given": p.consent_given, "consent_date": p.consent_date, "created_at": p.created_at,
                    "guardian_name": g.full_name if g else "", "guardian_relation": g.relation if g else "",
                    "guardian_phone": g.phone if g else "", "guardian_user_id": g.user_id if g else None}

    def save_patient(self, user: User, data: Dict, patient_id: Optional[int] = None) -> int:
        if not can(user, "manage_patients"):
            raise AuthError("Only staff can add or edit patients.")
        name = validate_name(data.get("full_name", ""), "full_name", "Patient name")
        age_group = data.get("age_group")
        if age_group not in AGE_GROUPS:
            raise ValidationError("Choose Child or Adult.", "age_group")
        dob = data.get("date_of_birth")
        if dob is not None:
            if dob > date.today():
                raise ValidationError("Date of birth can't be in the future.", "date_of_birth")
            age = age_from_dob(dob)
            if age is not None and age > 120:
                raise ValidationError("Please check the date of birth.", "date_of_birth")
            if age is not None and (age_group == "child") != (age < 18):
                raise ValidationError(f"Age {age} doesn't match '{age_group}'. Children are under 18.", "age_group")
        hearing = data.get("hearing_level") or "Not known"
        language = data.get("language") or "English"
        if hearing not in HEARING_LEVELS or language not in LANGUAGES:
            raise ValidationError("Choose a hearing level and language from the lists.")
        if not data.get("consent_given"):
            who = "the parent or guardian's" if age_group == "child" else "the patient's"
            raise ValidationError(f"Record {who} consent before saving their data.", "consent")
        g_name = (data.get("guardian_name") or "").strip()
        g_phone = data.get("guardian_phone") or ""
        if age_group == "child" and not g_name:
            raise ValidationError("A child needs a parent or guardian name.", "guardian_name")
        if g_name:
            g_name = validate_name(g_name, "guardian_name", "Guardian name")
            g_phone = validate_phone(g_phone, required=age_group == "child")
        with self.db.Session() as s:
            if patient_id:
                p = self._check(s, user, patient_id)
                action = "PATIENT_UPDATE"
            else:
                p = Patient(created_by_id=user.id)
                s.add(p)
                action = "PATIENT_CREATE"
            consent_changed = not p.consent_given
            p.full_name, p.age_group, p.date_of_birth = name, age_group, dob
            p.hearing_level, p.language = hearing, language
            p.consent_given = True
            if consent_changed or p.consent_date is None:
                p.consent_date = data.get("consent_date") or date.today()
            if g_name:
                g = s.get(Guardian, p.guardian_id) if p.guardian_id else None
                if g is None:
                    g = Guardian(full_name=g_name)
                    s.add(g)
                    s.flush()
                    p.guardian_id = g.id
                g.full_name, g.relation, g.phone = g_name, (data.get("guardian_relation") or "")[:30], g_phone
                link = data.get("guardian_user_id") or None
                if link:
                    account = s.get(User, link)
                    if account is None or account.role != "guardian":
                        raise ValidationError("The linked login must be a Guardian account.", "guardian_user_id")
                g.user_id = link
            elif p.guardian_id:
                p.guardian_id = None
            s.flush()
            self.db.audit(s, user, action, "patient", p.id, name)
            s.commit()
            return p.id

    def delete_patient(self, user: User, patient_id: int) -> None:
        if not can(user, "delete_patient"):
            raise AuthError("Only an Admin can delete a patient's records.")
        with self.db.Session() as s:
            p = self._check(s, user, patient_id)
            guardian_id = p.guardian_id
            s.delete(p)
            s.flush()
            if guardian_id and not s.scalar(select(Patient.id).where(Patient.guardian_id == guardian_id)):
                g = s.get(Guardian, guardian_id)
                if g:
                    s.delete(g)
            # the name is not kept: the log only says that patient #id was deleted
            self.db.audit(s, user, "PATIENT_DELETE", "patient", patient_id, "all records deleted on request")
            s.commit()

    # ----- sessions -----
    def start_session(self, user: User, patient_id: int) -> int:
        if not can(user, "run_session"):
            raise AuthError("You can't start sessions.")
        with self.db.Session() as s:
            p = self._check(s, user, patient_id)
            sess = TherapySession(patient_id=p.id, user_id=user.id)
            s.add(sess)
            s.flush()
            self.db.audit(s, user, "SESSION_START", "session", sess.id, p.full_name)
            s.commit()
            return sess.id

    def end_session(self, user: Optional[User], session_id: int, modes: str = "") -> None:
        with self.db.Session() as s:
            sess = s.get(TherapySession, session_id)
            if sess is None or sess.ended_at is not None:
                return
            sess.ended_at = now()
            sess.modes = modes[:60]
            minutes = (sess.ended_at - sess.started_at).total_seconds() / 60
            self.db.audit(s, user, "SESSION_END", "session", sess.id, f"{minutes:.0f} min, {modes or 'no activity'}")
            s.commit()

    def close_open_sessions(self) -> int:
        """Sessions left open by a crash or power cut are closed at the time of their last activity."""
        with self.db.Session() as s:
            fixed = 0
            for sess in s.scalars(select(TherapySession).where(TherapySession.ended_at.is_(None))):
                last = max([sess.started_at]
                           + list(s.scalars(select(SignEvent.at).where(SignEvent.session_id == sess.id)))
                           + list(s.scalars(select(PracticeAttempt.at).where(PracticeAttempt.session_id == sess.id))))
                sess.ended_at = last
                fixed += 1
            s.commit()
            return fixed

    def log_sign(self, session_id: int, sign: str, confidence: float) -> None:
        with self.db.Session() as s:
            s.add(SignEvent(session_id=session_id, sign=sign[:24], confidence=float(confidence)))
            s.commit()

    def log_attempt(self, session_id: int, target: str, answer: Optional[str], correct: bool,
                    skipped: bool = False, seconds: float = 0.0) -> None:
        with self.db.Session() as s:
            s.add(PracticeAttempt(session_id=session_id, target=target[:24], answer=(answer or None) and answer[:24],
                                  correct=bool(correct), skipped=bool(skipped), seconds=round(float(seconds), 2)))
            s.commit()

    # ----- notes -----
    def add_note(self, user: User, patient_id: int, text: str, session_id: Optional[int] = None) -> int:
        if not can(user, "add_note"):
            raise AuthError("Only staff can write notes.")
        text = (text or "").strip()
        if not 2 <= len(text) <= 2000:
            raise ValidationError("A note needs 2–2000 characters.", "note")
        with self.db.Session() as s:
            p = self._check(s, user, patient_id)
            note = Note(patient_id=p.id, session_id=session_id, user_id=user.id, text=text)
            s.add(note)
            s.flush()
            self.db.audit(s, user, "NOTE_ADD", "patient", p.id, p.full_name)
            s.commit()
            return note.id

    def list_notes(self, user: User, patient_id: int) -> List[Dict]:
        with self.db.Session() as s:
            self._check(s, user, patient_id)
            rows = s.execute(select(Note, User.full_name).outerjoin(User, Note.user_id == User.id)
                             .where(Note.patient_id == patient_id).order_by(Note.created_at.desc()))
            return [{"id": n.id, "text": n.text, "at": n.created_at, "by": by or "(deleted user)"} for n, by in rows]

    # ----- statistics -----
    def patient_stats(self, user: User, patient_id: int) -> Dict:
        with self.db.Session() as s:
            self._check(s, user, patient_id)
            sessions = list(s.execute(select(TherapySession, User.full_name)
                                      .outerjoin(User, TherapySession.user_id == User.id)
                                      .where(TherapySession.patient_id == patient_id)
                                      .order_by(TherapySession.started_at.desc())))
            sids = [x.id for x, _ in sessions]
            attempts = list(s.scalars(select(PracticeAttempt).where(PracticeAttempt.session_id.in_(sids))
                                      .order_by(PracticeAttempt.at))) if sids else []
            signs = list(s.scalars(select(SignEvent).where(SignEvent.session_id.in_(sids))
                                   .order_by(SignEvent.at))) if sids else []
        answered = [a for a in attempts if not a.skipped]
        per_letter = defaultdict(lambda: [0, 0])
        daily = defaultdict(lambda: {"correct": 0, "attempts": 0, "signs": 0})
        for a in answered:
            per_letter[a.target][0] += a.correct
            per_letter[a.target][1] += 1
            d = daily[a.at.date()]
            d["correct"] += a.correct
            d["attempts"] += 1
        for e in signs:
            daily[e.at.date()]["signs"] += 1
        sess_attempts, sess_signs = defaultdict(lambda: [0, 0]), defaultdict(int)
        for a in answered:
            sess_attempts[a.session_id][0] += a.correct
            sess_attempts[a.session_id][1] += 1
        for e in signs:
            sess_signs[e.session_id] += 1
        recent = []
        total_minutes = 0.0
        for sess, by in sessions:
            end = sess.ended_at or now()
            minutes = max(0.0, (end - sess.started_at).total_seconds() / 60)
            total_minutes += minutes
            c, n = sess_attempts[sess.id]
            recent.append({"id": sess.id, "started_at": sess.started_at, "minutes": minutes, "by": by or "(deleted user)",
                           "modes": sess.modes or ("in progress" if sess.ended_at is None else ""),
                           "signs": sess_signs[sess.id], "attempts": n, "accuracy": _accuracy(c, n)})
        letters = {k: (_accuracy(c, n), n) for k, (c, n) in per_letter.items()}
        mastered = sorted(k for k, (acc, n) in letters.items() if n >= MASTERED_MIN_TRIES and acc >= MASTERED_ACCURACY)
        weakest = [k for k, _ in sorted(((k, v) for k, v in letters.items() if v[1] >= 3), key=lambda kv: kv[1][0])
                   if letters[k][0] < MASTERED_ACCURACY][:5]
        correct = sum(a.correct for a in answered)
        streak = best = 0
        for a in answered:
            streak = streak + 1 if a.correct else 0
            best = max(best, streak)
        sign_counts = defaultdict(int)
        for e in signs:
            sign_counts[e.sign] += 1
        return {
            "sessions": len(sessions), "minutes": total_minutes, "attempts": len(answered),
            "skipped": len(attempts) - len(answered), "accuracy": _accuracy(correct, len(answered)),
            "signs": len(signs), "best_streak": best, "mastered": mastered, "weakest": weakest,
            "daily": [(d, _accuracy(v["correct"], v["attempts"]), v["attempts"], v["signs"])
                      for d, v in sorted(daily.items())],
            "letters": letters, "recent": recent,
            "top_signs": sorted(sign_counts.items(), key=lambda kv: -kv[1])[:10],
            "avg_seconds": (sum(a.seconds for a in answered if a.correct) / correct) if correct else None,
        }

    def home_stats(self, user: User) -> Dict:
        patients = self.list_patients(user)
        today_start = datetime.combine(date.today(), datetime.min.time())
        cutoff = now() - timedelta(days=NOT_SEEN_DAYS)
        ids = [p["id"] for p in patients]
        recent, today_count = [], 0
        if ids:
            with self.db.Session() as s:
                rows = s.execute(select(TherapySession, Patient.full_name, User.full_name)
                                 .join(Patient, TherapySession.patient_id == Patient.id)
                                 .outerjoin(User, TherapySession.user_id == User.id)
                                 .where(TherapySession.patient_id.in_(ids))
                                 .order_by(TherapySession.started_at.desc()).limit(12))
                recent = [{"time": sess.started_at, "patient": pname, "patient_id": sess.patient_id, "by": uname or "",
                           "open": sess.ended_at is None,
                           "minutes": ((sess.ended_at or now()) - sess.started_at).total_seconds() / 60}
                          for sess, pname, uname in rows]
                today_count = s.scalar(select(func.count(TherapySession.id)).where(
                    TherapySession.patient_id.in_(ids), TherapySession.started_at >= today_start))
        active = [p for p in patients if p["last_visit"] and p["last_visit"] >= now() - timedelta(days=30)]
        not_seen = sorted([p for p in patients if not p["last_visit"] or p["last_visit"] < cutoff],
                          key=lambda p: p["last_visit"] or datetime.min)
        return {"total": len(patients), "children": sum(p["age_group"] == "child" for p in patients),
                "adults": sum(p["age_group"] == "adult" for p in patients), "active": len(active),
                "today_count": today_count, "recent": recent, "not_seen": not_seen}

    # ----- export -----
    def export_patient_json(self, user: User, patient_id: int, path: str) -> str:
        """Everything stored about one patient, for a data request or a transfer to another clinic."""
        if not can(user, "export"):
            raise AuthError("You can't export records.")
        info = self.get_patient(user, patient_id)
        stats = self.patient_stats(user, patient_id)
        notes = self.list_notes(user, patient_id) if can(user, "add_note") else []
        with self.db.Session() as s:
            sids = list(s.scalars(select(TherapySession.id).where(TherapySession.patient_id == patient_id)))
            attempts = list(s.scalars(select(PracticeAttempt).where(PracticeAttempt.session_id.in_(sids)))) if sids else []
            signs = list(s.scalars(select(SignEvent).where(SignEvent.session_id.in_(sids)))) if sids else []
            self.db.audit(s, user, "PATIENT_EXPORT", "patient", patient_id, "JSON (all data)")
            s.commit()
        payload = {
            "exported_at": now().isoformat(), "exported_by": user.username,
            "patient": {k: (v.isoformat() if isinstance(v, (date, datetime)) else v) for k, v in info.items()},
            "sessions": [{**r, "started_at": r["started_at"].isoformat()} for r in stats["recent"]],
            "practice_attempts": [{"session_id": a.session_id, "target": a.target, "answer": a.answer,
                                   "correct": a.correct, "skipped": a.skipped, "seconds": a.seconds,
                                   "at": a.at.isoformat()} for a in attempts],
            "sign_events": [{"session_id": e.session_id, "sign": e.sign, "confidence": round(e.confidence, 3),
                             "at": e.at.isoformat()} for e in signs],
            "notes": [{**n, "at": n["at"].isoformat()} for n in notes],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return path

    def export_patient_csv(self, user: User, patient_id: int, path: str) -> str:
        """One row per logged activity, easy to open in Excel."""
        if not can(user, "export"):
            raise AuthError("You can't export records.")
        info = self.get_patient(user, patient_id)
        with self.db.Session() as s:
            sids = list(s.scalars(select(TherapySession.id).where(TherapySession.patient_id == patient_id)))
            attempts = list(s.scalars(select(PracticeAttempt).where(PracticeAttempt.session_id.in_(sids)))) if sids else []
            signs = list(s.scalars(select(SignEvent).where(SignEvent.session_id.in_(sids)))) if sids else []
            self.db.audit(s, user, "PATIENT_EXPORT", "patient", patient_id, "CSV")
            s.commit()
        rows = [(a.at, "practice", a.session_id, a.target, a.answer or "", "skipped" if a.skipped else
                 ("correct" if a.correct else "wrong"), f"{a.seconds:.1f}", "") for a in attempts]
        rows += [(e.at, "recognize", e.session_id, e.sign, e.sign, "", "", f"{e.confidence:.2f}") for e in signs]
        rows.sort()
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([f"Patient: {info['full_name']}", f"Exported {now():%Y-%m-%d %H:%M}"])
            w.writerow(["time", "activity", "session", "target_or_sign", "answer", "result", "seconds", "confidence"])
            for r in rows:
                w.writerow([r[0].strftime("%Y-%m-%d %H:%M:%S"), *r[1:]])
        return path

    def record_report(self, user: User, patient_id: int, kind: str) -> None:
        with self.db.Session() as s:
            self.db.audit(s, user, "REPORT_" + kind.upper(), "patient", patient_id)
            s.commit()
